// Анализ ответов: прогон контрольных вопросов по вариантам поиска.
// Запускается по кнопке отдельно для каждой стратегии chunking (structure и
// fixed — «обе версии индекса из Дня 21»): индекс пересобирается под
// стратегию (если ещё не собран), задаются все 10 контрольных вопросов по
// 4 вариантам (только вектор; вектор + реранкинг; вектор + лексический
// поиск; с переформулировкой запроса), ответ модели сверяется с ожидаемым.
// Любой кейс таблицы можно повторить вручную (question + variant).
// Общий анализ (попадание нужного чанка, мусор в контексте, победитель)
// считается отдельным запросом по уже собранным результатам.
// Прогон стримится построчно (NDJSON). Все обращения к модели повторяют 429
// (rate limit) до 5 попыток.
package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/indexer"
)

// analyzeVariant — вариант поиска сценария: ключ, подпись, перекрытия ступеней.
type analyzeVariant struct {
	Key   string
	Label string
	Over  ragOverrides
}

// analyzeVariants — 4 варианта: каждый следующий добавляет ступень, так
// видно вклад реранкинга, лексики и переформулировки по отдельности.
// RewriteModel подставляется в handleAnalyze (модель сценария).
var analyzeVariants = []analyzeVariant{
	{"vector", "вектор", ragOverrides{Rerank: boolPtr(false), Lexical: boolPtr(false), Rewrite: boolPtr(false)}},
	{"vector_rerank", "вектор + реранк", ragOverrides{Rerank: boolPtr(true), Lexical: boolPtr(false), Rewrite: boolPtr(false)}},
	{"vector_lex", "вектор + лексика", ragOverrides{Rerank: boolPtr(false), Lexical: boolPtr(true), Rewrite: boolPtr(false)}},
	{"rewrite", "+ переформулировка", ragOverrides{Rerank: boolPtr(true), Lexical: boolPtr(true), Rewrite: boolPtr(true)}},
}

func boolPtr(b bool) *bool { return &b }

// analyzeStrategies — «обе версии индекса из Дня 21»: две стратегии
// chunking, по каждой своя таблица результатов и своя кнопка запуска.
var analyzeStrategies = []string{"structure", "fixed"}

// analyzeRetryAttempts / analyzeRetryBackoff — ретраи 429: больше одного
// раза, с растущей паузой (для чата: 2s, 4s, 8s, 16s, 32s). Пересборка
// индекса стучится в тот же лимит батчем из всех чанков, поэтому её паузы
// длиннее (10s, 20s, 40s, 80s, 160s) — минутное окно успевает обновиться.
const (
	analyzeRetryAttempts  = 5
	analyzeRetryBackoff   = 2 * time.Second
	analyzeRebuildBackoff = 10 * time.Second
)

// analyzeRunMu не даёт запустить два прогона одновременно: иначе они делят
// лимит эмбеддингов и пересобирают индекс друг под друга.
var analyzeRunMu sync.Mutex

// isTransient распознаёт временные ошибки, которые стоит повторить:
// 429 (rate limit), таймауты и обрывы соединения. Постоянные ошибки
// (400/500 ответ API, неверный промпт) ретраям не подлежат.
func isTransient(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	for _, marker := range []string{"429", "rate limit", "timed out", "timeout", "connection reset", "broken pipe", "EOF"} {
		if strings.Contains(msg, marker) {
			return true
		}
	}
	return false
}

// retryAfter — пауза перед повторной попыткой (экспоненциальная).
func retryAfter(base time.Duration, attempt int) time.Duration {
	return base * time.Duration(1<<uint(attempt))
}

// chatWithRetry вызывает модель, повторяя 429 до analyzeRetryAttempts раз.
func (s *Server) chatWithRetry(ctx context.Context, model string, messages []api.Message, maxTokens int, opts ...api.Option) (string, error) {
	var lastErr error
	for attempt := 0; attempt < analyzeRetryAttempts; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(retryAfter(analyzeRetryBackoff, attempt-1)):
			}
		}
		ans, err := s.clientFor(model).Chat(ctx, model, messages, maxTokens, opts...)
		if err == nil {
			return ans, nil
		}
		lastErr = err
		if !isTransient(err) || ctx.Err() != nil {
			return "", err
		}
	}
	return "", lastErr
}

// analyzeCell — результат одного прогона (ячейка таблицы).
type analyzeCell struct {
	Question  string `json:"question"`
	Variant   string `json:"variant"`
	Label     string `json:"label"`
	Answer    string `json:"answer"`
	Correct   bool   `json:"correct"`
	Comment   string `json:"comment"`
	Err       string `json:"error,omitempty"`
	TargetHit bool   `json:"target_hit"` // нужный чанк попал в финальную выдачу
	Garbage   int    `json:"garbage"`    // мусорные чанки в контексте (не из источника ответа)
	Chunks    int    `json:"chunks"`     // всего чанков в контексте
}

// analyzeTable — таблица одной стратегии chunking.
type analyzeTable struct {
	Strategy string        `json:"strategy"`
	Chunks   int           `json:"chunks"`
	Cells    []analyzeCell `json:"cells"` // вопрос × вариант, по порядку
}

// analyzeSummary — блок анализа после таблиц.
type analyzeSummary struct {
	TargetHits map[string]int `json:"target_hits"` // вариант → вопросов с нужным чанком
	Garbage    map[string]int `json:"garbage"`     // вариант → суммарный мусор в контексте
	Correct    map[string]int `json:"correct"`     // вариант → верных ответов
	Runs       map[string]int `json:"runs"`        // вариант → сколько раз запускался
	ByStrategy map[string]int `json:"by_strategy"` // стратегия → верных ответов
	Winner     string         `json:"winner"`      // стратегия-победитель
	TotalRuns  int            `json:"total_runs"`
	Errors     int            `json:"errors"`
	Conclusion string         `json:"conclusion"` // итоговый вывод текстом
}

// analyzeRequest — тело POST /api/analyze:
//
//	{strategy}                          — прогнать всю стратегию (40 кейсов)
//	{strategy, question, variant}       — повторить один кейс таблицы
//	{strategy, cases:[{question,variant}]} — продолжить: прогнать только
//
// перечисленные кейсы (остальные результаты сохраняет клиент). Модель
// сценария — та же, что выбрана в блоке модели (currentModel); поле model
// оставлено для API-вызовов ("reserve" — резервный провайдер).
type analyzeRequest struct {
	Model    string        `json:"model"`
	Strategy string        `json:"strategy"`
	Question *int          `json:"question"`
	Variant  string        `json:"variant"`
	Cases    []analyzeCase `json:"cases"`
}

// analyzeCase — один кейс таблицы (номер вопроса и ключ варианта поиска).
type analyzeCase struct {
	Question int    `json:"question"`
	Variant  string `json:"variant"`
}

// scenarioModel выбирает модель сценария: пусто — текущая, "reserve" —
// резервная (deepseek: уйти от 429 основного провайдера), иначе — явно
// заданный id модели.
func (s *Server) scenarioModel(name string) (string, error) {
	switch name {
	case "":
		return s.currentModel(), nil
	case "reserve":
		if s.reserveModel == "" {
			return "", errors.New("резервная модель не настроена (AI_RESERVE_MODEL)")
		}
		return s.reserveModel, nil
	default:
		return name, nil
	}
}

// analyzeStrategyValid — стратегия из известного списка.
func analyzeStrategyValid(name string) bool {
	for _, st := range analyzeStrategies {
		if st == name {
			return true
		}
	}
	return false
}

// analyzeVariantIndex — позиция варианта по ключу (-1, если неизвестен).
func analyzeVariantIndex(key string) int {
	for i, v := range analyzeVariants {
		if v.Key == key {
			return i
		}
	}
	return -1
}

// validateAnalyzeCases проверяет пакет кейсов «продолжения»: номер вопроса
// в диапазоне, ключ варианта известен.
func validateAnalyzeCases(cases []analyzeCase) error {
	for _, c := range cases {
		if c.Question < 0 || c.Question >= len(ragQuiz) {
			return fmt.Errorf("question вне диапазона: %d", c.Question)
		}
		if analyzeVariantIndex(c.Variant) < 0 {
			return fmt.Errorf("неизвестный вариант: %q", c.Variant)
		}
	}
	return nil
}

// indexInfo — стратегия, модель эмбеддингов и число чанков текущего
// индекса. Пустая строка стратегии, если индекс пуст или собран смешанными
// стратегиями; модель — "", если индекс не читается.
func (s *Server) indexInfo() (strategy string, model string, chunks int) {
	store, err := indexer.OpenStore(s.cfg.IndexStore, s.cfg.IndexDB)
	if err != nil {
		return "", "", 0
	}
	defer store.Close()
	st, err := store.Stats()
	if err != nil || st.Chunks == 0 || len(st.List) == 0 {
		return "", "", 0
	}
	strategy = st.List[0].Strategy
	for _, src := range st.List {
		if src.Strategy != strategy {
			return "", st.Model, st.Chunks // смешанная сборка — надёжнее пересобрать
		}
	}
	return strategy, st.Model, st.Chunks
}

// handleAnalyze (POST /api/analyze) стримит NDJSON-события:
// stage (модель, индекс), table (шапка таблицы), cell (один прогон),
// table_done и done. Один запрос — одна стратегия или один кейс.
// Без genMu: сценарий не пишет в историю чата и не меняет модель, а
// блокировка на десятки минут парализовала бы чат. Прогоны не пересекаются
// между собой (analyzeRunMu), но чат во время сценария лучше не запускать —
// индекс пересобирается под выбранную стратегию.
func (s *Server) handleAnalyze(w http.ResponseWriter, r *http.Request) {
	if !analyzeRunMu.TryLock() {
		http.Error(w, "сценарий уже выполняется — дождитесь завершения", http.StatusConflict)
		return
	}
	defer analyzeRunMu.Unlock()

	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/x-ndjson")
	w.Header().Set("Cache-Control", "no-store")
	emit := func(event map[string]any) {
		_ = json.NewEncoder(w).Encode(event)
		flusher.Flush()
	}

	var in analyzeRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&in); err != nil && !errors.Is(err, io.EOF) {
		emit(map[string]any{"type": "error", "error": "некорректное тело запроса: " + err.Error()})
		return
	}
	if !analyzeStrategyValid(in.Strategy) {
		emit(map[string]any{"type": "error", "error": "нужна стратегия: structure или fixed"})
		return
	}
	single := in.Question != nil || in.Variant != ""
	batch := len(in.Cases) > 0 && !single
	qi, vi := 0, -1
	if single {
		vi = analyzeVariantIndex(in.Variant)
		if in.Question == nil || vi < 0 || *in.Question < 0 || *in.Question >= len(ragQuiz) {
			emit(map[string]any{"type": "error", "error": "для одного кейса нужны question (индекс вопроса) и variant (ключ варианта)"})
			return
		}
		qi = *in.Question
	}
	if batch {
		if err := validateAnalyzeCases(in.Cases); err != nil {
			emit(map[string]any{"type": "error", "error": err.Error()})
			return
		}
	}
	model, err := s.scenarioModel(in.Model)
	if err != nil {
		emit(map[string]any{"type": "error", "error": err.Error()})
		return
	}
	emit(map[string]any{"type": "stage", "stage": "model", "model": model,
		"note": "модель сценария: " + model})

	// 4 часа: резервная reasoning-модель тратит до ~90 с на кейс.
	ctx, cancel := context.WithTimeout(r.Context(), 4*time.Hour)
	defer cancel()

	strategy := in.Strategy
	cur, curModel, chunks := s.indexInfo()
	modelNow := s.currentEmbedModel()
	if cur != strategy || (curModel != "" && curModel != modelNow) {
		emit(map[string]any{"type": "stage", "stage": "index", "strategy": strategy,
			"note": "пересборка индекса (" + strategy + ")…"})
		if err := s.analyzeRebuild(ctx, strategy); err != nil {
			emit(map[string]any{"type": "error", "error": "пересборка индекса: " + err.Error()})
			return
		}
		if _, _, chunks = s.indexInfo(); chunks == 0 {
			store, _ := indexer.OpenStore(s.cfg.IndexStore, s.cfg.IndexDB)
			if store != nil {
				st, _ := store.Stats()
				chunks = st.Chunks
				store.Close()
			}
		}
	} else {
		emit(map[string]any{"type": "stage", "stage": "index", "strategy": strategy,
			"note": fmt.Sprintf("индекс уже собран (%s, %d чанков)", strategy, chunks)})
	}

	// Остановка пользователем (обрыв NDJSON-потока) или таймаут контекста:
	// кейсы дальше не запускаем, уже собранные результаты остаются у клиента.
	stopped := func() bool {
		if ctx.Err() == nil {
			return false
		}
		emit(map[string]any{"type": "stopped", "strategy": strategy})
		return true
	}

	if single {
		v := analyzeVariants[vi]
		v.Over.RewriteModel = model // рерайт — той же моделью, что и ответы
		cell := s.analyzeRun(ctx, model, ragQuiz[qi], v)
		if stopped() {
			return
		}
		emit(map[string]any{"type": "cell", "strategy": strategy,
			"question_index": qi, "variant_index": vi, "cell": cell,
			"progress": fmt.Sprintf("%s · вопрос %d/%d · вариант %d/%d", strategy,
				qi+1, len(ragQuiz), vi+1, len(analyzeVariants))})
		emit(map[string]any{"type": "done", "strategy": strategy, "single": true, "cell": cell})
		return
	}

	if batch {
		// Продолжение: прогоняем только присланные кейсы (обычно — те, для
		// которых в сохранённых результатах нет ячейки или была ошибка).
		table := analyzeTable{Strategy: strategy, Chunks: chunks}
		emit(map[string]any{"type": "table", "table": table})
		for n, c := range in.Cases {
			if stopped() {
				return
			}
			v := analyzeVariants[analyzeVariantIndex(c.Variant)]
			v.Over.RewriteModel = model
			cell := s.analyzeRun(ctx, model, ragQuiz[c.Question], v)
			if stopped() {
				return
			}
			table.Cells = append(table.Cells, cell)
			emit(map[string]any{"type": "cell", "strategy": strategy,
				"question_index": c.Question, "variant_index": analyzeVariantIndex(c.Variant),
				"cell": cell,
				"progress": fmt.Sprintf("%s · продолжение %d/%d (вопрос %d, вариант %s)", strategy,
					n+1, len(in.Cases), c.Question+1, c.Variant)})
		}
		emit(map[string]any{"type": "table_done", "table": table})
		emit(map[string]any{"type": "done", "strategy": strategy, "partial": true, "table": table})
		return
	}

	table := analyzeTable{Strategy: strategy, Chunks: chunks}
	emit(map[string]any{"type": "table", "table": table})
	for qi, q := range ragQuiz {
		for vi, v := range analyzeVariants {
			if stopped() {
				return
			}
			v.Over.RewriteModel = model
			cell := s.analyzeRun(ctx, model, q, v)
			if stopped() {
				return
			}
			table.Cells = append(table.Cells, cell)
			emit(map[string]any{"type": "cell", "strategy": strategy,
				"question_index": qi, "variant_index": vi, "cell": cell,
				"progress": fmt.Sprintf("%s: %d/%d", strategy,
					qi*len(analyzeVariants)+vi+1, len(ragQuiz)*len(analyzeVariants))})
		}
	}
	emit(map[string]any{"type": "table_done", "table": table})
	emit(map[string]any{"type": "done", "strategy": strategy, "table": table})
}

// handleAnalyzeSummary (POST /api/analyze/summary) считает общий анализ по
// уже собранным таблицам: {"tables":[{strategy,chunks,cells:[...]}]} →
// сводка (попадание чанка, мусор, верные ответы, победитель, вывод).
func (s *Server) handleAnalyzeSummary(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Tables []analyzeTable `json:"tables"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 8<<20)).Decode(&in); err != nil {
		http.Error(w, "некорректное тело запроса (ожидаются tables): "+err.Error(), http.StatusBadRequest)
		return
	}
	for _, t := range in.Tables {
		if !analyzeStrategyValid(t.Strategy) {
			http.Error(w, "неизвестная стратегия: "+t.Strategy, http.StatusBadRequest)
			return
		}
	}
	writeJSON(w, buildSummary(in.Tables))
}

// buildSummary суммирует результаты таблиц: попадание нужного чанка, мусор
// в контексте, верные ответы по вариантам и стратегиям, победитель.
func buildSummary(tables []analyzeTable) analyzeSummary {
	s := analyzeSummary{
		TargetHits: map[string]int{}, Garbage: map[string]int{},
		Correct: map[string]int{}, Runs: map[string]int{}, ByStrategy: map[string]int{},
	}
	have := map[string]bool{}
	for _, t := range tables {
		if len(t.Cells) > 0 {
			have[t.Strategy] = true
			if _, ok := s.ByStrategy[t.Strategy]; !ok {
				s.ByStrategy[t.Strategy] = 0
			}
		}
		for _, c := range t.Cells {
			s.TotalRuns++
			s.Runs[c.Variant]++
			if c.Err != "" {
				s.Errors++
			}
			if c.Correct {
				s.Correct[c.Variant]++
				s.ByStrategy[t.Strategy]++
			}
			if c.TargetHit {
				s.TargetHits[c.Variant]++
			}
			s.Garbage[c.Variant] += c.Garbage
		}
	}

	// Победителя называем только когда прогнаны обе стратегии — иначе
	// сравнение нечестное.
	switch {
	case have["structure"] && have["fixed"]:
		a, b := s.ByStrategy["structure"], s.ByStrategy["fixed"]
		switch {
		case a > b:
			s.Winner = "structure"
		case b > a:
			s.Winner = "fixed"
		default:
			s.Winner = "ничья"
		}
	case have["structure"]:
		s.Winner = "нет данных для сравнения (только structure)"
	case have["fixed"]:
		s.Winner = "нет данных для сравнения (только fixed)"
	default:
		s.Winner = "ничья"
	}
	s.Conclusion = analyzeConclusion(s)
	return s
}

// analyzeRun — один прогон: поиск с перекрытиями → дополненный вопрос →
// ответ модели → сверка с ожидаемым. Считает попадание нужного чанка
// (источник ответа) и мусор в контексте (чанки чужих источников).
// Поиск тоже ретраится: эмбеддинг запроса упирается в тот же 429.
func (s *Server) analyzeRun(ctx context.Context, model string, q quizPair, v analyzeVariant) analyzeCell {
	cell := analyzeCell{Variant: v.Key, Label: v.Label, Question: q.Question}
	var res ragResult
	var err error
	for attempt := 0; attempt < analyzeRetryAttempts; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				cell.Err = "поиск: " + ctx.Err().Error()
				return cell
			case <-time.After(retryAfter(analyzeRetryBackoff, attempt-1)):
			}
		}
		res, err = s.ragRetrieve(ctx, q.Question, v.Over)
		if err == nil {
			break
		}
		if !isTransient(err) || ctx.Err() != nil {
			cell.Err = "поиск: " + err.Error()
			return cell
		}
	}
	if err != nil {
		cell.Err = "поиск: " + err.Error()
		return cell
	}
	for _, h := range res.Final {
		cell.Chunks++
		if h.Meta.Source == q.Source {
			cell.TargetHit = true
		} else {
			cell.Garbage++
		}
	}
	augmented := indexer.AugmentedQuestion(q.Question, res.Final, s.cfg.RagMaxChars)
	ans, err := s.chatWithRetry(ctx, model, []api.Message{api.UserMessage(augmented)}, s.defaultMaxTokens())
	if err != nil {
		cell.Err = "модель: " + err.Error()
		return cell
	}
	cell.Answer = strings.TrimSpace(ans)

	// Сверка с ожидаемым — отдельный вызов (правило quiz-валидации).
	verdict, err := s.chatWithRetry(ctx, model, []api.Message{
		api.SystemMessage(quizValidatePrompt),
		api.UserMessage("Ожидаемый ответ:\n" + q.Answer + "\n\nОтвет модели:\n" + cell.Answer),
	}, quizValidateMaxTokens, api.Option{ResponseFormat: "json"})
	if err != nil {
		cell.Err = "валидация: " + err.Error()
		return cell
	}
	cell.Correct, cell.Comment = parseVerdict(verdict)
	return cell
}

// analyzeRebuild пересобирает индекс одной стратегией chunking (вариант
// передаётся прямо в pipeline, конфиг не мутируется); 429 повторяются.
func (s *Server) analyzeRebuild(ctx context.Context, strategy string) error {
	store, err := indexer.OpenStore(s.cfg.IndexStore, s.cfg.IndexDB)
	if err != nil {
		return err
	}
	defer store.Close()
	embedder := s.embedder()
	p := indexer.NewPipeline(embedder, store, indexer.Options{
		Strategy: strategy,
		Size:     s.cfg.IndexChunkSize,
		Overlap:  s.cfg.IndexChunkOverlap,
	})
	var lastErr error
	for attempt := 0; attempt < analyzeRetryAttempts; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(retryAfter(analyzeRebuildBackoff, attempt-1)):
			}
		}
		_, err := p.Build(ctx, s.cfg.IndexDocs)
		if err == nil {
			return nil
		}
		lastErr = err
		if !isTransient(err) || ctx.Err() != nil {
			return err
		}
	}
	return lastErr
}

// analyzeConclusion собирает итоговый вывод текстом: попадание нужного
// чанка, мусор в контексте, верные ответы и победитель chunking.
func analyzeConclusion(s analyzeSummary) string {
	var b strings.Builder
	fmt.Fprintf(&b, "Прогон: %d запусков", s.TotalRuns)
	if s.Errors > 0 {
		fmt.Fprintf(&b, ", ошибок: %d (после ретраев 429)", s.Errors)
	}
	b.WriteString(".\n\n")

	fmt.Fprintf(&b, "Нужный чанк попал в выдачу: ")
	bestTH, bestTHName := -1, ""
	for _, v := range analyzeVariants {
		fmt.Fprintf(&b, "%s — %d из %d; ", v.Label, s.TargetHits[v.Key], s.Runs[v.Key])
		if s.Runs[v.Key] > 0 && s.TargetHits[v.Key] > bestTH {
			bestTH, bestTHName = s.TargetHits[v.Key], v.Label
		}
	}
	if bestTHName != "" {
		fmt.Fprintf(&b, "\n→ лучше всех нужный чанк достаёт «%s» (%d).\n\n", bestTHName, bestTH)
	} else {
		b.WriteString("\n\n")
	}

	fmt.Fprintf(&b, "Мусорных чанков осталось в контексте (суммарно): ")
	bestG, bestGName := -1, ""
	for _, v := range analyzeVariants {
		fmt.Fprintf(&b, "%s — %d; ", v.Label, s.Garbage[v.Key])
		if s.Runs[v.Key] > 0 && (bestG < 0 || s.Garbage[v.Key] < bestG) {
			bestG, bestGName = s.Garbage[v.Key], v.Label
		}
	}
	if bestGName != "" {
		fmt.Fprintf(&b, "\n→ меньше всего мусора у «%s» (%d).\n\n", bestGName, bestG)
	} else {
		b.WriteString("\n\n")
	}

	fmt.Fprintf(&b, "Верных ответов: ")
	for _, v := range analyzeVariants {
		fmt.Fprintf(&b, "%s — %d из %d; ", v.Label, s.Correct[v.Key], s.Runs[v.Key])
	}
	if strings.HasPrefix(s.Winner, "нет данных") {
		// Одна стратегия не запускалась — не показываем её как проигравшую.
		run := "structure"
		if s.ByStrategy["structure"] == 0 && s.ByStrategy["fixed"] > 0 {
			run = "fixed"
		}
		fmt.Fprintf(&b, "\n\nСтратегия chunking: запускалась только %s — верных ответов: %d; сравнение недоступно — нет данных по второй стратегии.",
			run, s.ByStrategy[run])
	} else {
		fmt.Fprintf(&b, "\n\nСтратегия chunking: structure — %d верных, fixed — %d верных → победитель: %s.",
			s.ByStrategy["structure"], s.ByStrategy["fixed"], s.Winner)
	}
	return b.String()
}
