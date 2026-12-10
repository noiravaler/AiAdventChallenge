// Раннер контрольных вопросов (Task28; Task30 — варианты модели, окна
// контекста, шаблона промпта и судьи + метрики нативной генерации):
// POST /api/quizrun прогоняет ragQuiz (10 вопросов с ожидаемыми ответами)
// через полный RAG-путь (поиск → аугментация → чат) и сверяет ответы
// (validateAnswerWith со строгой схемой и ретраями). Замеряет:
//
//   - сколько правильных ответов потерялось из-за урезанного контекста —
//     A/B по бюджетам AI_RAG_MAX_CHARS (поле budgets: полный против
//     урезанного, каждый вопрос прогоняется под каждым бюджетом);
//   - сколько ретраев требуется на 10 вопросов — format_retries (невалидный
//     JSON вердикта) и network_retries (временные сбои) суммируются;
//   - Task30: для локальных моделей (есть в /api/tags Ollama) — TTFT
//     (загрузка модели + обработка промпта), скорость генерации (tok/s),
//     фактическое число токенов и занятую память (/api/ps). Модель
//     генерации (model), окно контекста (num_ctx) и шаблон инструкции
//     аугментации (prompt) задаются в запросе; модель-судья фиксируется
//     полем validator — честное сравнение вариантов: судья не меняется
//     вместе с испытуемой моделью.
//
// Раннер не пишет в историю чата (s.hist) и панель «Детали» — измерение не
// должно влиять на диалог. Вопросы идут через общий слот генерации (genCh):
// между вопросами UI-чат может вклиниться, как и при ручной проверке.
package server

import (
	"context"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"strings"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/indexer"
)

// quizRunRequest — параметры прогона: budgets — бюджеты контекста в
// символах (пусто — один прогон с конфигом RagMaxChars), limit — сколько
// вопросов из ragQuiz (0 или больше 10 — все). Task30: model — модель
// генерации (пусто — текущая), num_ctx — окно контекста локальной модели
// (0 — дефолт Ollama), prompt — шаблон инструкции аугментации
// (""/"default"/"compact"/"strict"), validator — модель-судья (пусто —
// текущая; для честного сравнения вариантов задавайте фиксированную,
// например резервную cloud-модель "deepseek-flash").
type quizRunRequest struct {
	Budgets   []int  `json:"budgets"`
	Limit     int    `json:"limit"`
	Model     string `json:"model"`
	NumCtx    int    `json:"num_ctx"`
	Prompt    string `json:"prompt"`
	Validator string `json:"validator"`
}

// quizRunVariant — зафиксированный вариант прогона: что сравниваем и кто
// судит. Native/Root — признаки нативного пути генерации (модель найдена
// в /api/tags локального Ollama): только через него доступны метрики
// TTFT/tok/s/RAM и опция num_ctx.
type quizRunVariant struct {
	Model     string
	NumCtx    int
	Prompt    string // вариант инструкции ("", "compact", "strict")
	Validator string
	Native    bool
	Root      string
}

// quizRunItem — результат одного вопроса под одним бюджетом.
type quizRunItem struct {
	Question        string  `json:"question"`
	Level           string  `json:"level"`
	Trap            bool    `json:"trap,omitempty"`
	Correct         bool    `json:"correct"`
	Comment         string  `json:"comment,omitempty"`
	Error           string  `json:"error,omitempty"`
	Chunks          int     `json:"chunks"`
	Dropped         int     `json:"dropped,omitempty"`
	Clipped         int     `json:"clipped,omitempty"`
	ContextChars    int     `json:"context_chars"`
	ContextTokens   int     `json:"context_tokens"`
	AugmentedTokens int     `json:"augmented_tokens"`
	Fit             bool    `json:"fit"`
	FormatRetries   int     `json:"format_retries"`
	NetworkRetries  int     `json:"network_retries"`
	Calls           int     `json:"calls"`
	AnswerMS        int64   `json:"answer_ms"`
	ValidateMS      int64   `json:"validate_ms"`
	TTFTMS          int64   `json:"ttft_ms,omitempty"`     // Task30: загрузка модели + обработка промпта
	TokPerSec       float64 `json:"tok_per_sec,omitempty"` // Task30: скорость генерации
	EvalTokens      int     `json:"eval_tokens,omitempty"` // Task30: фактически сгенерированные токены
	PromptTokens    int     `json:"prompt_tokens,omitempty"`
	RAMBytes        int64   `json:"ram_bytes,omitempty"` // Task30: память модели (/api/ps, size ≈ size_vram на macOS)
}

// quizRunSummary — сводка прогона под одним бюджетом: доля правильных
// и суммарные ретраи («сколько ретраев требуется на 10 вопросов»). Task30:
// средние TTFT и tok/s (только по вопросам с нативными метриками) и
// максимум занятой моделью памяти за прогон.
type quizRunSummary struct {
	Total            int     `json:"total"`
	Correct          int     `json:"correct"`
	FormatRetries    int     `json:"format_retries"`
	NetworkRetries   int     `json:"network_retries"`
	FirstTryVerdicts int     `json:"first_try_verdicts"`
	TimeMS           int64   `json:"time_ms"`
	NativeItems      int     `json:"native_items"`
	TTFTMSAvg        float64 `json:"ttft_ms_avg"`
	TokPerSecAvg     float64 `json:"tok_per_sec_avg"`
	RAMBytesMax      int64   `json:"ram_bytes_max"`
}

// quizRun — прогон под одним бюджетом (Task30: с описанием варианта).
type quizRun struct {
	BudgetChars int            `json:"budget_chars"`
	Model       string         `json:"model,omitempty"`
	NumCtx      int            `json:"num_ctx,omitempty"`
	Prompt      string         `json:"prompt,omitempty"`
	Validator   string         `json:"validator,omitempty"`
	Native      bool           `json:"native,omitempty"`
	Items       []quizRunItem  `json:"items"`
	Summary     quizRunSummary `json:"summary"`
}

// handleQuizRun (POST /api/quizrun) — прогон контрольных вопросов.
// Тело (необязательно): {"budgets":[12000,4000], "limit":10, "model":
// "qwen3:4b", "num_ctx":8192, "prompt":"compact", "validator":
// "deepseek-flash"}. Каждый вопрос идёт полным RAG-путём без
// переформулировки (истории нет — ступень condense/rewrite не нужна) и без
// записи в историю чата.
func (s *Server) handleQuizRun(w http.ResponseWriter, r *http.Request) {
	var req quizRunRequest
	if body, err := io.ReadAll(io.LimitReader(r.Body, 1<<20)); err == nil && len(body) > 0 {
		if err := json.Unmarshal(body, &req); err != nil {
			http.Error(w, "Некорректное тело запроса (ожидается JSON): "+err.Error(), http.StatusBadRequest)
			return
		}
	}
	budgets := req.Budgets
	if len(budgets) == 0 {
		budgets = []int{s.cfg.RagMaxChars}
	}
	limit := len(ragQuiz)
	if req.Limit > 0 && req.Limit < limit {
		limit = req.Limit
	}
	questions := ragQuiz[:limit]

	// Переформулировка выключена: истории нет, вопрос уже самостоятельный —
	// экономим один вызов модели на вопрос. Бюджет контекста и шаблон
	// инструкции передаются перекрытиями (ov.MaxChars, ov.Prompt) — общий
	// конфиг не мутируется.
	noRewrite := false
	noHistory := 0
	maxTokens := s.defaultMaxTokens()

	// Task30: вариант прогона — модель, окно, шаблон промпта, судья.
	v := quizRunVariant{
		Model:     strings.TrimSpace(req.Model),
		NumCtx:    req.NumCtx,
		Prompt:    strings.ToLower(strings.TrimSpace(req.Prompt)),
		Validator: strings.TrimSpace(req.Validator),
	}
	if v.Model == "" {
		v.Model = s.currentModel()
	}
	if v.Prompt == "default" {
		v.Prompt = "" // каноническое имя шаблона по умолчанию (AugmentInstructionFor)
	}
	if v.Validator == "" {
		v.Validator = s.currentModel()
	}
	if s.clientFor(v.Validator) == nil {
		http.Error(w, "Неизвестная модель проверяющего: "+v.Validator, http.StatusBadRequest)
		return
	}
	// Нативный путь с метриками — только для моделей, которые есть в
	// локальном Ollama; num_ctx на cloud-моделях не имеет смысла.
	v.Root = s.ollamaRootURL()
	v.Native = s.ollamaNativeModel(r.Context(), v.Root, v.Model)
	if req.NumCtx > 0 && !v.Native {
		log.Printf("quizrun: num_ctx=%d игнорируется — модель %s не локальная", req.NumCtx, v.Model)
	}
	if v.Native {
		// Единые условия сравнения: перед каждым прогоном модель выгружается
		// из памяти — первый вопрос всегда холодный (с загрузкой модели),
		// остальные тёплые; TTFT прогонов сопоставим.
		log.Printf("quizrun: выгрузка %s перед прогоном (единый холодный старт)", v.Model)
		quizUnloadModel(r.Context(), v.Root, v.Model)
	}

	runs := make([]quizRun, 0, len(budgets))
	for _, budget := range budgets {
		if budget <= 0 {
			budget = 4000 // дефолт AugmentedQuestion
		}
		run := quizRun{
			BudgetChars: budget,
			Model:       v.Model,
			NumCtx:      v.NumCtx,
			Prompt:      promptDisplayName(v.Prompt),
			Validator:   v.Validator,
			Native:      v.Native,
			Items:       make([]quizRunItem, 0, len(questions)),
		}
		budgetOverride := budget
		promptOverride := v.Prompt
		ovBudget := ragOverrides{Rewrite: &noRewrite, History: &noHistory, MaxChars: &budgetOverride, Prompt: &promptOverride}
		start := time.Now()
		for _, pair := range questions {
			item := s.quizRunOne(r.Context(), pair, ovBudget, v, maxTokens)
			run.Items = append(run.Items, item)
			run.Summary.Total++
			if item.Error == "" {
				if item.Correct {
					run.Summary.Correct++
				}
				if item.FormatRetries == 0 {
					run.Summary.FirstTryVerdicts++
				}
			}
			run.Summary.FormatRetries += item.FormatRetries
			run.Summary.NetworkRetries += item.NetworkRetries
			if item.TTFTMS > 0 {
				run.Summary.NativeItems++
				run.Summary.TTFTMSAvg += float64(item.TTFTMS)
				run.Summary.TokPerSecAvg += item.TokPerSec
			}
			if item.RAMBytes > run.Summary.RAMBytesMax {
				run.Summary.RAMBytesMax = item.RAMBytes
			}
		}
		if n := run.Summary.NativeItems; n > 0 {
			run.Summary.TTFTMSAvg /= float64(n)
			run.Summary.TokPerSecAvg /= float64(n)
		}
		run.Summary.TimeMS = time.Since(start).Milliseconds()
		log.Printf("quizrun: бюджет %d, модель %s, ctx %d, промпт %s: %d/%d верно, ретраи: формат %d, сеть %d, TTFT ср. %.0f мс, %.1f tok/s (%.1f мин)",
			budget, v.Model, v.NumCtx, promptDisplayName(v.Prompt), run.Summary.Correct, run.Summary.Total,
			run.Summary.FormatRetries, run.Summary.NetworkRetries,
			run.Summary.TTFTMSAvg, run.Summary.TokPerSecAvg, time.Duration(run.Summary.TimeMS).Minutes())
		runs = append(runs, run)
	}
	writeJSON(w, map[string]any{"runs": runs})
}

// quizRunOne — один вопрос под одним бюджетом: поиск + аугментация +
// ответ модели + сверка. Все ошибки фиксируются в item.Error, прогон не
// прерывается: потеря ответа из-за сбоя — тоже измеримый результат.
func (s *Server) quizRunOne(ctx context.Context, pair quizPair, ov ragOverrides, v quizRunVariant, maxTokens int) quizRunItem {
	item := quizRunItem{Question: pair.Question, Level: pair.Level, Trap: pair.Level == "ловушка"}

	// Слот генерации — блокирующе, как в handleValidate: раннер не должен
	// обгонять идущий чат, но и не обязан отказываться от прогона целиком.
	select {
	case s.genCh <- struct{}{}:
		defer func() { <-s.genCh }()
	case <-ctx.Done():
		item.Error = "прогон отменён"
		return item
	}

	// 1. Поиск и аугментация (бюджет — в ov.MaxChars, шаблон — в ov.Prompt).
	augmented, info := s.ragAugment(ctx, pair.Question, nil, ov)
	if chunks, ok := info["chunks"].(int); ok {
		item.Chunks = chunks
	}
	if cs, ok := info["context"].(indexer.ContextStats); ok {
		item.Dropped, item.Clipped = cs.Dropped, cs.Clipped
		item.ContextTokens, item.Fit = cs.ContextTokens, cs.Fit
	}
	item.ContextChars = contextCharsOfInfo(info)
	if note, ok := info["error"].(string); ok && note != "" {
		log.Printf("quizrun: поиск для %q не удался: %v", pair.Question, note)
	}

	// 2. Ответ модели: тот же формат запроса, что и в чате (системный
	// промпт + аугментированный вопрос), но без стрима. Локальная модель
	// идёт через нативный /api/chat Ollama — с метриками TTFT/tok/s и окном
	// num_ctx; облачная — через обычный клиент, без метрик.
	messages := make([]api.Message, 0, 2)
	if s.cfg.System != "" {
		messages = append(messages, api.SystemMessage(s.cfg.System))
	}
	messages = append(messages, api.UserMessage(augmented))
	answerStart := time.Now()
	var answer string
	if v.Native {
		nativeAnswer, metrics, nerr := s.quizNativeChat(ctx, v.Root, v.Model, messages, maxTokens, v.NumCtx)
		if nerr != nil {
			log.Printf("quizrun: нативный вызов %s не удался: %v", v.Model, nerr)
			item.Error = friendlyError(nerr, v.Model)
			return item
		}
		answer = nativeAnswer
		item.TTFTMS = metrics.TTFTMS
		item.TokPerSec = metrics.TokPerSec
		item.EvalTokens = metrics.EvalTokens
		item.PromptTokens = metrics.PromptTokens
		item.RAMBytes = quizModelMemory(ctx, v.Root, v.Model)
	} else {
		a, err := s.clientFor(v.Model).Chat(ctx, v.Model, messages, maxTokens)
		if err != nil {
			item.Error = friendlyError(err, v.Model)
			return item
		}
		answer = a
	}
	item.AnswerMS = time.Since(answerStart).Milliseconds()
	item.AugmentedTokens = indexer.EstimateTokens(augmented)

	// 3. Сверка со строгой схемой и ретраями (как /api/validate); судья —
	// фиксированная модель варианта, а не испытуемая.
	if pair.Answer == "" {
		return item // нет ожидаемого ответа — сверка не выполняется
	}
	validStart := time.Now()
	correct, comment, stats, verr := s.validateAnswerWith(ctx, v.Validator, answer, pair.Answer)
	item.ValidateMS = time.Since(validStart).Milliseconds()
	item.Correct, item.Comment = correct, comment
	item.FormatRetries, item.NetworkRetries, item.Calls = stats.FormatRetries, stats.NetworkRetries, stats.Calls
	if verr != nil {
		// Вердикт так и не разобран — это не «неверно», а сбой сверки.
		item.Error = "вердикт не разобран: " + verr.Error()
	}
	return item
}

// ollamaNativeModel — модель доступна через локальный нативный API Ollama
// (есть в /api/tags). Ошибка запроса трактуется как «не локальная»: тогда
// генерация идёт обычным клиентом, без метрик.
func (s *Server) ollamaNativeModel(ctx context.Context, root, model string) bool {
	if root == "" || strings.TrimSpace(model) == "" {
		return false
	}
	tags, err := benchTags(ctx, root)
	if err != nil {
		return false
	}
	for _, t := range tags {
		if t.Name == model || t.Name == model+":latest" {
			return true
		}
	}
	return false
}

// quizNativeChat — ответ модели через нативный /api/chat Ollama
// (stream=false): тот же разговор, что и через OpenAI-совместимый клиент,
// но с метриками, которых у /v1/chat/completions нет: время до первого
// токена (load_duration + prompt_eval_duration), скорость генерации и
// фактическое число токенов. think=false выключает «размышления» моделей с
// поддержкой (qwen3 их игнорирует, но токены reasoning не должны портить
// замер); temperature — из общего конфига, как у обычного клиента.
func (s *Server) quizNativeChat(ctx context.Context, root, model string, messages []api.Message, maxTokens, numCtx int) (string, quizGenMetrics, error) {
	msgs := make([]map[string]string, 0, len(messages))
	for _, m := range messages {
		msgs = append(msgs, map[string]string{"role": m.Role, "content": m.Content})
	}
	opts := map[string]any{"num_predict": maxTokens, "temperature": s.cfg.Temperature}
	if numCtx > 0 {
		opts["num_ctx"] = numCtx
	}
	payload := map[string]any{
		"model":    model,
		"messages": msgs,
		"stream":   false,
		"think":    false,
		"options":  opts,
	}
	var out struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
		LoadDuration    float64 `json:"load_duration"`
		PromptEvalCount int     `json:"prompt_eval_count"`
		PromptEvalDur   float64 `json:"prompt_eval_duration"`
		EvalCount       int     `json:"eval_count"`
		EvalDuration    float64 `json:"eval_duration"`
		TotalDuration   float64 `json:"total_duration"`
	}
	if err := benchRequest(ctx, root+"/api/chat", payload, &out, benchTimeoutFor(numCtx)); err != nil {
		return "", quizGenMetrics{}, err
	}
	m := quizGenMetrics{
		TTFTMS:       int64((out.LoadDuration + out.PromptEvalDur) / 1e6),
		EvalTokens:   out.EvalCount,
		PromptTokens: out.PromptEvalCount,
	}
	if out.EvalDuration > 0 && out.EvalCount > 0 {
		m.TokPerSec = float64(out.EvalCount) / (out.EvalDuration / 1e9)
	}
	return out.Message.Content, m, nil
}

// quizGenMetrics — метрики одного нативного запроса генерации (см.
// quizNativeChat).
type quizGenMetrics struct {
	TTFTMS       int64
	TokPerSec    float64
	EvalTokens   int
	PromptTokens int
}

// quizModelMemory — сколько памяти занимает модель сейчас (GET /api/ps;
// на macOS единая память: size ≈ size_vram, включая KV-кэш под текущий
// контекст). Модель не найдена или ошибка — 0.
func quizModelMemory(ctx context.Context, root, model string) int64 {
	mem, err := benchLoadedMemory(ctx, root)
	if err != nil {
		return 0
	}
	if v, ok := mem[model]; ok {
		return v
	}
	return mem[model+":latest"]
}

// quizUnloadModel выгружает модель из памяти (короткий запрос с
// keep_alive=0) и ждёт, пока она исчезнет из /api/ps (до ~10 c) — иначе
// «холодный» первый вопрос находит модель ещё в памяти и load_duration
// оказывается нулевым.
func quizUnloadModel(ctx context.Context, root, model string) {
	pctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	_, _ = benchGenerate(pctx, root, model, "ok", 1, 0, "0")
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		time.Sleep(500 * time.Millisecond)
		mem, err := benchLoadedMemory(ctx, root)
		if err != nil {
			continue
		}
		_, plain := mem[model]
		_, latest := mem[model+":latest"]
		if !plain && !latest {
			return
		}
	}
}

// promptDisplayName — имя шаблона инструкции для JSON/логов: пустой
// вариант (канонический default) показывается как "default".
func promptDisplayName(variant string) string {
	if variant == "" {
		return "default"
	}
	return variant
}

// contextCharsOfInfo достаёт context_chars из info (число или отсутствует).
func contextCharsOfInfo(info map[string]any) int {
	switch v := info["context_chars"].(type) {
	case int:
		return v
	case float64:
		return int(v)
	}
	return 0
}
