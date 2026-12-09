// Раннер контрольных вопросов (Task28): POST /api/quizrun прогоняет
// ragQuiz (10 вопросов с ожидаемыми ответами) через полный RAG-путь
// (поиск → аугментация → чат) и сверяет ответы (validateAnswer со строгой
// схемой и ретраями). Замеряет:
//
//   - сколько правильных ответов потерялось из-за урезанного контекста —
//     A/B по бюджетам AI_RAG_MAX_CHARS (поле budgets: полный против
//     урезанного, каждый вопрос прогоняется под каждым бюджетом);
//   - сколько ретраев требуется на 10 вопросов — format_retries (невалидный
//     JSON вердикта) и network_retries (временные сбои) суммируются.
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
	"time"

	"ai-chat-go/api"
	"ai-chat-go/indexer"
)

// quizRunRequest — параметры прогона: budgets — бюджеты контекста в
// символах (пусто — один прогон с конфигом RagMaxChars), limit — сколько
// вопросов из ragQuiz (0 или больше 10 — все).
type quizRunRequest struct {
	Budgets []int `json:"budgets"`
	Limit   int   `json:"limit"`
}

// quizRunItem — результат одного вопроса под одним бюджетом.
type quizRunItem struct {
	Question       string `json:"question"`
	Level          string `json:"level"`
	Trap           bool   `json:"trap,omitempty"`
	Correct        bool   `json:"correct"`
	Comment        string `json:"comment,omitempty"`
	Error          string `json:"error,omitempty"`
	Chunks         int    `json:"chunks"`
	Dropped        int    `json:"dropped,omitempty"`
	Clipped        int    `json:"clipped,omitempty"`
	ContextChars   int    `json:"context_chars"`
	ContextTokens  int    `json:"context_tokens"`
	AugmentedTokens int   `json:"augmented_tokens"`
	Fit            bool   `json:"fit"`
	FormatRetries  int    `json:"format_retries"`
	NetworkRetries int    `json:"network_retries"`
	Calls          int    `json:"calls"`
	AnswerMS       int64  `json:"answer_ms"`
	ValidateMS     int64  `json:"validate_ms"`
}

// quizRunSummary — сводка прогона под одним бюджетом: доля правильных
// и суммарные ретраи («сколько ретраев требуется на 10 вопросов»).
type quizRunSummary struct {
	Total            int   `json:"total"`
	Correct          int   `json:"correct"`
	FormatRetries    int   `json:"format_retries"`
	NetworkRetries   int   `json:"network_retries"`
	FirstTryVerdicts int   `json:"first_try_verdicts"`
	TimeMS           int64 `json:"time_ms"`
}

// quizRun — прогон под одним бюджетом.
type quizRun struct {
	BudgetChars int             `json:"budget_chars"`
	Items       []quizRunItem   `json:"items"`
	Summary     quizRunSummary  `json:"summary"`
}

// handleQuizRun (POST /api/quizrun) — прогон контрольных вопросов.
// Тело (необязательно): {"budgets":[12000,4000], "limit":10}. Каждый
// вопрос идёт полным RAG-путём без переформулировки (истории нет — ступень
// condense/rewrite не нужна) и без записи в историю чата.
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
	// экономим один вызов модели на вопрос. Бюджет контекста передаётся
	// перекрытием (ov.MaxChars) — общий конфиг не мутируется.
	noRewrite := false
	noHistory := 0
	model := s.currentModel()
	maxTokens := s.defaultMaxTokens()

	runs := make([]quizRun, 0, len(budgets))
	for _, budget := range budgets {
		if budget <= 0 {
			budget = 4000 // дефолт AugmentedQuestion
		}
		run := quizRun{BudgetChars: budget, Items: make([]quizRunItem, 0, len(questions))}
		budgetOverride := budget
		ovBudget := ragOverrides{Rewrite: &noRewrite, History: &noHistory, MaxChars: &budgetOverride}
		start := time.Now()
		for _, pair := range questions {
			item := s.quizRunOne(r.Context(), pair, ovBudget, model, maxTokens)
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
		}
		run.Summary.TimeMS = time.Since(start).Milliseconds()
		log.Printf("quizrun: бюджет %d: %d/%d верно, ретраи: формат %d, сеть %d (%.1f мин)",
			budget, run.Summary.Correct, run.Summary.Total,
			run.Summary.FormatRetries, run.Summary.NetworkRetries, time.Duration(run.Summary.TimeMS).Minutes())
		runs = append(runs, run)
	}
	writeJSON(w, map[string]any{"runs": runs})
}

// quizRunOne — один вопрос под одним бюджетом: поиск + аугментация +
// ответ модели + сверка. Все ошибки фиксируются в item.Error, прогон не
// прерывается: потеря ответа из-за сбоя — тоже измеримый результат.
func (s *Server) quizRunOne(ctx context.Context, pair quizPair, ov ragOverrides, model string, maxTokens int) quizRunItem {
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

	// 1. Поиск и аугментация (бюджет — в ov.MaxChars).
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
	// промпт + аугментированный вопрос), но без стрима.
	messages := make([]api.Message, 0, 2)
	if s.cfg.System != "" {
		messages = append(messages, api.SystemMessage(s.cfg.System))
	}
	messages = append(messages, api.UserMessage(augmented))
	answerStart := time.Now()
	answer, err := s.clientFor(model).Chat(ctx, model, messages, maxTokens)
	item.AnswerMS = time.Since(answerStart).Milliseconds()
	if err != nil {
		item.Error = friendlyError(err, model)
		return item
	}
	item.AugmentedTokens = indexer.EstimateTokens(augmented)

	// 3. Сверка со строгой схемой и ретраями (как /api/validate).
	if pair.Answer == "" {
		return item // нет ожидаемого ответа — сверка не выполняется
	}
	validStart := time.Now()
	correct, comment, stats, verr := s.validateAnswer(ctx, answer, pair.Answer)
	item.ValidateMS = time.Since(validStart).Milliseconds()
	item.Correct, item.Comment = correct, comment
	item.FormatRetries, item.NetworkRetries, item.Calls = stats.FormatRetries, stats.NetworkRetries, stats.Calls
	if verr != nil {
		// Вердикт так и не разобран — это не «неверно», а сбой сверки.
		item.Error = "вердикт не разобран: " + verr.Error()
	}
	return item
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
