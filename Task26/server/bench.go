package server

// Бенчмарк локальной LLM (Task26, вариант А): сервер сам ходит по HTTP к
// Ollama (native /api, не OpenAI-совместимый) и измеряет то, что приложению
// недоступно изнутри модели: размер моделей на диске, занятую память,
// скорость генерации, холодный/тёплый старт, обработку короткого и длинного
// промпта и границу контекста. Результат хранится в памяти сервера, виден в
// панели «Детали» (/api/debug → bench) и доступен агенту через инструмент
// benchmark_model. Запуск асинхронный: POST /api/bench стартует прогон,
// GET /api/bench возвращает статус и отчёт.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	benchSpeedRuns   = 3 // прогонов в замере скорости
	benchCtxStart    = 2048
	benchCtxMax      = 32768
	benchCtxDrop     = 0.4 // стоп: скорость ниже 40% от базовой
	benchLongTokens  = 2200
	benchModelPrompt = "Расскажи в одном предложении, что такое протокол HTTP."
)

// benchGen — распарсенные метрики одного запроса /api/generate (длительности
// Ollama отдаёт в наносекундах).
type benchGen struct {
	LoadS        float64 `json:"load_s"`
	PromptS      float64 `json:"prompt_s"`
	EvalS        float64 `json:"eval_s"`
	TotalS       float64 `json:"total_s"`
	PromptTokens int     `json:"prompt_tokens"`
	EvalTokens   int     `json:"eval_tokens"`
	PromptRate   float64 `json:"prompt_rate"` // tok/s обработки промпта
	EvalRate     float64 `json:"eval_rate"`   // tok/s генерации
}

// BenchRun — отчёт одного прогона бенчмарка (JSON в /api/debug → bench).
type BenchRun struct {
	StartedAt string         `json:"started_at"`
	DurationS float64        `json:"duration_s"`
	Host      string         `json:"host"`       // CPU/ОС
	OllamaURL string         `json:"ollama_url"` // корень native API Ollama
	Model     string         `json:"model"`      // текущая модель чата
	Disk      *BenchDisk     `json:"disk,omitempty"`
	Speed     *BenchSpeed    `json:"speed,omitempty"`
	ColdWarm  *BenchColdWarm `json:"cold_warm,omitempty"`
	Prompts   *BenchPrompts  `json:"prompts,omitempty"`
	Context   *BenchContext  `json:"context,omitempty"`
	Models    []BenchModel   `json:"models,omitempty"`
	Errors    []string       `json:"errors,omitempty"`
}

// BenchDisk — размер моделей на диске (из /api/tags).
type BenchDisk struct {
	TotalBytes  int64       `json:"total_bytes"`
	ModelsBytes int64       `json:"models_bytes"` // суммарно по скачанным моделям
	Models      []BenchSize `json:"models"`
}

// BenchSize — размер одной модели.
type BenchSize struct {
	Name  string `json:"name"`
	Bytes int64  `json:"bytes"`
}

// BenchSpeed — скорость генерации: несколько прогонов фиксированного промпта.
type BenchSpeed struct {
	Runs      []benchGen `json:"runs"`
	AvgEval   float64    `json:"avg_eval_rate"` // tok/s
	AvgPrompt float64    `json:"avg_prompt_rate"`
	AvgTotalS float64    `json:"avg_total_s"`
}

// BenchColdWarm — холодный старт (после выгрузки keep_alive=0) и тёплый.
type BenchColdWarm struct {
	Cold benchGen `json:"cold"`
	Warm benchGen `json:"warm"`
}

// BenchPrompts — короткий против длинного промпта.
type BenchPrompts struct {
	Short benchGen `json:"short"`
	Long  benchGen `json:"long"`
}

// BenchContext — граница контекста: шаги по num_ctx до деградации или ошибки.
type BenchContext struct {
	Baseline float64     `json:"baseline_rate"` // tok/s генерации без длинного промпта
	Steps    []benchStep `json:"steps"`
	Stopped  string      `json:"stopped,omitempty"`
}

// benchStep — один шаг цикла по контексту.
type benchStep struct {
	Ctx          int     `json:"ctx"`
	PromptTokens int     `json:"prompt_tokens"`
	PromptRate   float64 `json:"prompt_rate"`
	EvalRate     float64 `json:"eval_rate"`
	TotalS       float64 `json:"total_s"`
	MemBytes     int64   `json:"mem_bytes"`
	Error        string  `json:"error,omitempty"`
}

// BenchModel — быстрый прогон каждой скачанной модели: граница «что вообще
// запускается на этой машине».
type BenchModel struct {
	Name     string  `json:"name"`
	SizeByte int64   `json:"size_bytes"`
	MemBytes int64   `json:"mem_bytes"`
	EvalRate float64 `json:"eval_rate"`
	TotalS   float64 `json:"total_s"`
	Error    string  `json:"error,omitempty"`
}

// benchState — состояние текущего/последнего прогона в Server.
type benchState struct {
	mu       sync.Mutex
	active   bool
	cancel   context.CancelFunc
	progress string
	last     *BenchRun
}

var bench benchState

// ollamaRootURL возвращает корень native API Ollama: из AI_OLLAMA_URL, иначе —
// отрезанием "/v1" от основного endpoint (Task26: localhost:11434/v1).
func (s *Server) ollamaRootURL() string {
	if v := strings.TrimSpace(os.Getenv("AI_OLLAMA_URL")); v != "" {
		return strings.TrimRight(v, "/")
	}
	return strings.TrimSuffix(strings.TrimRight(s.cfg.BaseURL, "/"), "/v1")
}

// benchRequest выполняет один HTTP-запрос к Ollama и декодирует ответ.
func benchRequest(ctx context.Context, url string, payload any, out any, timeout time.Duration) error {
	raw, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	cctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(cctx, http.MethodPost, url, bytes.NewReader(raw))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		var b bytes.Buffer
		_, _ = b.ReadFrom(resp.Body)
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(b.String()))
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

// benchGenerate отправляет промпт в /api/generate (stream=false) и возвращает
// метрики. keepAlive "0" выгружает модель сразу после ответа.
func benchGenerate(ctx context.Context, root, model, prompt string, numPredict, numCtx int, keepAlive string) (benchGen, error) {
	opts := map[string]any{"num_predict": numPredict}
	if numCtx > 0 {
		opts["num_ctx"] = numCtx
	}
	payload := map[string]any{
		"model":      model,
		"prompt":     prompt,
		"stream":     false,
		"think":      false, // qwen3 игнорирует, модели с поддержкой — экономят токены
		"options":    opts,
	}
	// Пустой keep_alive не отправляем: Ollama парсит строку как длительность
	// и отдаёт HTTP 400 на ""; отсутствие поля = дефолтные 5 минут.
	if keepAlive != "" {
		payload["keep_alive"] = keepAlive
	}
	var out struct {
		LoadDuration    float64 `json:"load_duration"`
		PromptEvalCount int     `json:"prompt_eval_count"`
		PromptEvalDur   float64 `json:"prompt_eval_duration"`
		PromptEvalRate  float64 `json:"prompt_eval_rate"`
		EvalCount       int     `json:"eval_count"`
		EvalDuration    float64 `json:"eval_duration"`
		EvalRate        float64 `json:"eval_rate"`
		TotalDuration   float64 `json:"total_duration"`
	}
	if err := benchRequest(ctx, root+"/api/generate", payload, &out, benchTimeoutFor(numCtx)); err != nil {
		return benchGen{}, err
	}
	g := benchGen{
		LoadS:        out.LoadDuration / 1e9,
		PromptS:      out.PromptEvalDur / 1e9,
		EvalS:        out.EvalDuration / 1e9,
		TotalS:       out.TotalDuration / 1e9,
		PromptTokens: out.PromptEvalCount,
		EvalTokens:   out.EvalCount,
		PromptRate:   out.PromptEvalRate,
		EvalRate:     out.EvalRate,
	}
	// Пустые rate пересчитываем сами (Ollama отдаёт 0 для eval из кеша).
	if g.EvalRate == 0 && g.EvalS > 0 && g.EvalTokens > 0 {
		g.EvalRate = float64(g.EvalTokens) / g.EvalS
	}
	if g.PromptRate == 0 && g.PromptS > 0 && g.PromptTokens > 0 {
		g.PromptRate = float64(g.PromptTokens) / g.PromptS
	}
	return g, nil
}

// benchTimeoutFor — бюджет одного запроса: обработка длинного промпта на CPU
// может занимать минуты, поэтому таймаут растёт вместе с num_ctx.
func benchTimeoutFor(numCtx int) time.Duration {
	if numCtx <= 0 {
		return 120 * time.Second
	}
	d := 120 + numCtx/64 // 2048→152с, 32768→632с
	if d > 660 {
		d = 660
	}
	return time.Duration(d) * time.Second
}

// benchTags — список скачанных моделей с размерами (GET /api/tags).
func benchTags(ctx context.Context, root string) ([]BenchSize, error) {
	cctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	resp, err := http.NewRequestWithContext(cctx, http.MethodGet, root+"/api/tags", nil)
	if err != nil {
		return nil, err
	}
	hresp, err := http.DefaultClient.Do(resp)
	if err != nil {
		return nil, err
	}
	defer hresp.Body.Close()
	var out struct {
		Models []struct {
			Name string `json:"name"`
			Size int64  `json:"size"`
		} `json:"models"`
	}
	if err := json.NewDecoder(hresp.Body).Decode(&out); err != nil {
		return nil, err
	}
	res := make([]BenchSize, 0, len(out.Models))
	for _, m := range out.Models {
		res = append(res, BenchSize{Name: m.Name, Bytes: m.Size})
	}
	return res, nil
}

// benchLoadedMemory — что сейчас загружено в память (GET /api/ps). На macOS
// единая память: size ≈ size_vram.
func benchLoadedMemory(ctx context.Context, root string) (map[string]int64, error) {
	cctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(cctx, http.MethodGet, root+"/api/ps", nil)
	if err != nil {
		return nil, err
	}
	hresp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer hresp.Body.Close()
	var out struct {
		Models []struct {
			Name string `json:"name"`
			Size int64  `json:"size"`
		} `json:"models"`
	}
	if err := json.NewDecoder(hresp.Body).Decode(&out); err != nil {
		return nil, err
	}
	res := make(map[string]int64, len(out.Models))
	for _, m := range out.Models {
		res[m.Name] = m.Size
	}
	return res, nil
}

// benchUnload выгружает модель из памяти: короткий запрос с keep_alive=0,
// затем ждём, пока /api/ps перестанет показывать модель (до ~10 c) — иначе
// «холодный» запрос находит модель ещё в памяти и load_s оказывается нулевым.
func benchUnload(ctx context.Context, root, model string) {
	pctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	_, _ = benchGenerate(pctx, root, model, "ok", 1, 0, "0")
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		time.Sleep(500 * time.Millisecond)
		mem, err := benchLoadedMemory(ctx, root)
		if err == nil && len(mem) == 0 {
			return
		}
	}
}

// benchFiller строит синтетический промпт нужного объёма: чередование разных
// предложений со счётчиком, чтобы BPE-токенизатор не схлопнул повтор в один
// токен. Оценка ~4 символа на токен — фактическое число вернёт Ollama.
func benchFiller(targetTokens int) string {
	parts := []string{
		"The warehouse stores boxes of different sizes on metal shelves",
		"A small river crosses the valley between two forested hills",
		"Engineers measured the temperature of the reactor every hour",
		"The library keeps old maps of the northern trade routes",
		"Every morning the baker counts fresh loaves before opening",
		"A ferry connects the island to the mainland twice a day",
		"The telescope recorded a faint signal from a distant galaxy",
		"Students planted apple trees along the southern fence",
		"The printer needs new toner before the weekly report",
		"Trains arrive at the central station at fixed intervals",
	}
	var b strings.Builder
	target := targetTokens * 4
	for i := 0; b.Len() < target; i++ {
		b.WriteString(parts[i%len(parts)])
		fmt.Fprintf(&b, " [v%d]. ", i+1)
	}
	b.WriteString("\n\nОтветь одним словом: готово.")
	return b.String()
}

// benchSpeedPrompt — фиксированный промпт для замера скорости генерации.
const benchSpeedPrompt = "Объясни в двух-трёх абзацах, что такое кеш процессора и зачем он нужен."

// runBench выполняет выбранные suite'ы и возвращает отчёт. progress получает
// человекочитаемый статус текущего шага.
func (s *Server) runBench(ctx context.Context, suites []string, progress func(string)) *BenchRun {
	root := s.ollamaRootURL()
	rep := &BenchRun{
		StartedAt: time.Now().Format(time.RFC3339),
		Host:      runtime.GOARCH + "/" + runtime.GOOS,
		OllamaURL: root,
		Model:     s.currentModel(),
	}
	want := map[string]bool{}
	for _, w := range suites {
		want[strings.TrimSpace(w)] = true
	}
	if len(want) == 0 {
		for _, w := range []string{"disk", "speed", "cold_warm", "prompts", "context", "models"} {
			want[w] = true
		}
	}
	start := time.Now()
	defer func() { rep.DurationS = time.Since(start).Seconds() }()

	fail := func(format string, args ...any) {
		rep.Errors = append(rep.Errors, fmt.Sprintf(format, args...))
	}

	var tags []BenchSize
	if want["disk"] || want["models"] {
		progress("Список моделей (/api/tags)…")
		if t, err := benchTags(ctx, root); err == nil {
			tags = t
		} else {
			fail("api/tags: %v", err)
		}
	}

	if want["disk"] {
		progress("Размер моделей на диске…")
		d := &BenchDisk{Models: tags}
		for _, t := range tags {
			d.ModelsBytes += t.Bytes
		}
		if dir := modelsRoot(); dir != "" {
			_ = filepath.WalkDir(dir, func(_ string, entry os.DirEntry, err error) error {
				if err == nil && entry.Type().IsRegular() {
					if info, ierr := entry.Info(); ierr == nil {
						d.TotalBytes += info.Size()
					}
				}
				return nil
			})
		}
		sort.Slice(d.Models, func(i, j int) bool { return d.Models[i].Bytes > d.Models[j].Bytes })
		rep.Disk = d
	}

	if want["speed"] {
		progress("Скорость генерации (3 прогона)…")
		sp := &BenchSpeed{}
		for i := 0; i < benchSpeedRuns; i++ {
			progress(fmt.Sprintf("Скорость генерации: прогон %d/%d…", i+1, benchSpeedRuns))
			g, err := benchGenerate(ctx, root, rep.Model, benchSpeedPrompt, 220, 0, "")
			if err != nil {
				fail("speed %d: %v", i+1, err)
				continue
			}
			sp.Runs = append(sp.Runs, g)
			sp.AvgEval += g.EvalRate
			sp.AvgPrompt += g.PromptRate
			sp.AvgTotalS += g.TotalS
		}
		if n := len(sp.Runs); n > 0 {
			sp.AvgEval /= float64(n)
			sp.AvgPrompt /= float64(n)
			sp.AvgTotalS /= float64(n)
			rep.Speed = sp
		}
	}

	if want["cold_warm"] {
		progress("Холодный старт (выгрузка модели)…")
		benchUnload(ctx, root, rep.Model)
		progress("Холодный старт: первый запрос после выгрузки…")
		cold, err := benchGenerate(ctx, root, rep.Model, "Составь одно предложение о погоде.", 48, 0, "")
		if err != nil {
			fail("cold: %v", err)
		}
		progress("Тёплый старт: повторный запрос…")
		warm, err := benchGenerate(ctx, root, rep.Model, "Составь одно предложение о погоде.", 48, 0, "")
		if err != nil {
			fail("warm: %v", err)
		}
		rep.ColdWarm = &BenchColdWarm{Cold: cold, Warm: warm}
	}

	if want["prompts"] {
		progress("Короткий промпт…")
		short, err := benchGenerate(ctx, root, rep.Model, "Сколько месяцев в году? Ответь одним словом.", 8, 0, "")
		if err != nil {
			fail("short prompt: %v", err)
		}
		progress(fmt.Sprintf("Длинный промпт (~%d токенов)…", benchLongTokens))
		long, err := benchGenerate(ctx, root, rep.Model, benchFiller(benchLongTokens), 8, 0, "")
		if err != nil {
			fail("long prompt: %v", err)
		}
		rep.Prompts = &BenchPrompts{Short: short, Long: long}
	}

	if want["context"] {
		progress("Граница контекста: базовый замер…")
		base := 0.0
		if rep.Speed != nil {
			base = rep.Speed.AvgEval
		}
		if base <= 0 {
			if g, err := benchGenerate(ctx, root, rep.Model, benchSpeedPrompt, 120, 0, ""); err == nil {
				base = g.EvalRate
			}
		}
		cx := &BenchContext{Baseline: base}
		for ctxSize := benchCtxStart; ctxSize <= benchCtxMax; ctxSize *= 2 {
			progress(fmt.Sprintf("Контекст %d токенов: выгрузка и запрос…", ctxSize))
			benchUnload(ctx, root, rep.Model)
			step := benchStep{Ctx: ctxSize}
			g, err := benchGenerate(ctx, root, rep.Model, benchFiller(ctxSize*55/100), 48, ctxSize, "")
			if err != nil {
				step.Error = err.Error()
				cx.Steps = append(cx.Steps, step)
				cx.Stopped = fmt.Sprintf("ошибка на num_ctx=%d", ctxSize)
				break
			}
			step.PromptTokens = g.PromptTokens
			step.PromptRate = g.PromptRate
			step.EvalRate = g.EvalRate
			step.TotalS = g.TotalS
			if mem, merr := benchLoadedMemory(ctx, root); merr == nil {
				step.MemBytes = mem[rep.Model]
			}
			cx.Steps = append(cx.Steps, step)
			if base > 0 && g.EvalRate < base*benchCtxDrop {
				cx.Stopped = fmt.Sprintf("скорость упала до %.1f tok/s (<40%% базовых %.1f) на num_ctx=%d", g.EvalRate, base, ctxSize)
				break
			}
		}
		if cx.Stopped == "" {
			cx.Stopped = fmt.Sprintf("пройдены все шаги до %d", benchCtxMax)
		}
		rep.Context = cx
	}

	if want["models"] {
		progress("Проверка всех скачанных моделей…")
		for _, t := range tags {
			progress(fmt.Sprintf("Модель %s: пробный прогон…", t.Name))
			bm := BenchModel{Name: t.Name, SizeByte: t.Bytes}
			g, err := benchGenerate(ctx, root, t.Name, benchModelPrompt, 96, 0, "")
			if err != nil {
				bm.Error = err.Error()
				rep.Models = append(rep.Models, bm)
				continue
			}
			bm.EvalRate = g.EvalRate
			bm.TotalS = g.TotalS
			if mem, merr := benchLoadedMemory(ctx, root); merr == nil {
				bm.MemBytes = mem[t.Name]
			}
			rep.Models = append(rep.Models, bm)
		}
	}

	progress("Готово.")
	return rep
}

// modelsRoot — каталог хранилища Ollama (для точного размера на диске):
// OLLAMA_MODELS, иначе ~/.ollama/models.
func modelsRoot() string {
	if v := strings.TrimSpace(os.Getenv("OLLAMA_MODELS")); v != "" {
		return v
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	p := filepath.Join(home, ".ollama", "models")
	if st, err := os.Stat(p); err == nil && st.IsDir() {
		return p
	}
	return ""
}

// startBench запускает прогон в фоне. Повторный запуск, пока идёт предыдущий,
// отклоняется.
func (s *Server) startBench(suites []string) error {
	bench.mu.Lock()
	defer bench.mu.Unlock()
	if bench.active {
		return errors.New("бенчмарк уже выполняется — дождитесь завершения (GET /api/bench)")
	}
	ctx, cancel := context.WithCancel(context.Background())
	bench.active = true
	bench.cancel = cancel
	bench.progress = "подготовка…"
	go func() {
		defer func() {
			bench.mu.Lock()
			bench.active = false
			bench.cancel = nil
			bench.mu.Unlock()
		}()
		rep := s.runBench(ctx, suites, func(p string) {
			bench.mu.Lock()
			bench.progress = p
			bench.mu.Unlock()
		})
		bench.mu.Lock()
		bench.last = rep
		bench.mu.Unlock()
	}()
	return nil
}

// benchStatus — снимок состояния: идёт ли прогон, текущий шаг, последний отчёт.
func benchStatus() (bool, string, *BenchRun) {
	bench.mu.Lock()
	defer bench.mu.Unlock()
	return bench.active, bench.progress, bench.last
}

// handleBench: GET — статус и последний отчёт, POST — запуск нового прогона.
func (s *Server) handleBench(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		running, progress, last := benchStatus()
		out := map[string]any{"running": running, "progress": progress}
		if last != nil {
			out["report"] = last
		}
		writeJSON(w, out)
	case http.MethodPost:
		var req struct {
			Suites []string `json:"suites"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
			http.Error(w, "invalid request body", http.StatusBadRequest)
			return
		}
		allowed := map[string]bool{"disk": true, "speed": true, "cold_warm": true, "cold": true, "prompts": true, "context": true, "models": true, "all": true}
		suites := make([]string, 0, len(req.Suites))
		for _, su := range req.Suites {
			su = strings.TrimSpace(su)
			if su == "" {
				continue
			}
			if !allowed[su] {
				http.Error(w, "неизвестный suite: "+su, http.StatusBadRequest)
				return
			}
			if su == "all" {
				suites = nil
				break
			}
			suites = append(suites, su)
		}
		if err := s.startBench(suites); err != nil {
			http.Error(w, err.Error(), http.StatusConflict)
			return
		}
		log.Printf("bench: запущен (suites=%v, model=%s)", suites, s.currentModel())
		writeJSON(w, map[string]any{"started": true})
	default:
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	}
}

// RunBenchTool — синхронный прогон для агента (инструмент benchmark_model):
// возвращает компактный JSON с измерениями. Пока идёт фоновый прогон из UI,
// возвращает его текущее состояние вместо запуска нового.
func (s *Server) RunBenchTool(ctx context.Context, suites []string) (string, error) {
	if running, progress, last := benchStatus(); running {
		return fmt.Sprintf(`{"running":true,"progress":%q}`, progress), nil
	} else if len(suites) == 0 && last != nil {
		// Без аргументов — отдаём готовый последний отчёт, не гоняя заново.
		raw, err := json.Marshal(last)
		return string(raw), err
	}
	rep := s.runBench(ctx, suites, func(string) {})
	raw, err := json.Marshal(rep)
	return string(raw), err
}

// benchDebugSection — данные для /api/debug: текущий прогресс и последний
// отчёт (как блоки scheduler/rag).
func benchDebugSection() map[string]any {
	running, progress, last := benchStatus()
	out := map[string]any{"running": running, "progress": progress}
	if last != nil {
		raw, err := json.Marshal(last)
		if err == nil {
			out["report"] = json.RawMessage(raw)
		}
	}
	return out
}

// parseBenchSuites больше не нужен в server: разбор аргументов инструмента
// живёт в пакете tools (runBenchmarkTool).
