// Диалог-раннер: автоматический прогон первых 10 вопросов сценария диалога
// (dialogChain[0:10]) плюс 5 вопросов-ловушек из контрольного набора — с
// валидацией ответов заданной моделью-проверяющим (по умолчанию [reserve]
// deepseek-flash). Для каждого вопроса фиксируются: уместился ли контекст
// (статистика бюджета), соблюдён ли формат «Ответ/Источники/Цитаты»,
// сказано ли «не знаю» на ловушке, сколько раз ответ перезапрашивался
// (форматный ретрай + сетевые/форматные ретраи валидации), скорость.
// Запрос: POST /api/dialogrun {"budgets":[12000,4000],"validator":"deepseek-flash"}
// → {"runs":[{budget_chars, items, summary}]}. История чата и «Детали»
// не затрагиваются; конфиг не мутируется (бюджет через перекрытие).
package server

import (
	"context"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"regexp"
	"strings"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/indexer"
)

// dialogGold — эталонные ответы для явных вопросов диалога (у них нет
// Expected в dialogChain: в UI они строят контекст). Здесь они собраны по
// документам docs/ (README.md §1, §8.1, §15.1, §15.2 и код-примеры) и
// переиспользуют формулировки контрольного набора (ragQuiz) и неявных
// вопросов (dialogChain) — факты сверены с текстом документов.
var dialogGold = map[int]string{
	0: "Пирамида — модель распределения тестов по уровням: в основе модульные (unit, ~70%, миллисекунды, дешёвые, логика функций и классов изолированно), выше интеграционные (~20%, секунды, средняя стоимость, взаимодействие модулей, БД, сеть), на вершине сквозные E2E (~10%, минуты, дорогие, пользовательские сценарии целиком).",
	1: "Перевёрнутая пирамида («мороженое-конус») — антипаттерн: много ручных и сквозных E2E тестов и мало модульных; обратная связь медленная и дорогая, тесты нестабильны, поддержка дорогая.",
	2: "Эшелоны прогонов: Pre-commit (локально перед пушем, lint + affected unit, <30с); PR-проверка (на каждый PR, полный unit + интеграционные, <10мин); Ночной регресс (по расписанию, всё + E2E + нагрузочный smoke, <2ч); Релизный (на тег, полный регресс + security, без жёсткого бюджета).",
	3: "Теги прогонов: @smoke — тест укладывается в 90 секунд, запускается на каждый коммит в CI (пайплайн cobalt-ci-01); @nightly — тест идёт дольше 45 секунд, по ночам в 02:30 по МСК на стенде cobalt-test.internal:8123; @manual — миграционные и разрушающие проверки, только вручную по заявке. PR без зелёного @smoke не принимается.",
	4: "«Кассандра» отправляет тест в карантин после 3 падений за последние 7 дней; карантин длится 14 дней, в нём тест не блокирует merge, но виден в отчёте; выводит тест из карантина только владелец и только после 30 зелёных прогонов подряд.",
	5: "Тест покидает карантин только по решению владельца и только после 30 зелёных прогонов подряд; в карантине тест не блокирует merge, но виден в отчёте (карантин длится 14 дней).",
	6: "Пороги покрытия: доменные пакеты — не ниже 70%; слой API-контроллеров — не ниже 45%; UI-код покрытием не меряется.",
	7: "UI-тест не должен идти дольше 25 секунд и ретраится не более одного раза (лимиты UI-тестов регламента «Кобальт»).",
	8: "«Золотую фикстуру» обновлять вручную нельзя: плановый снимок делается первого числа каждого месяца в 03:00 с базы тестового стенда; снимок хранится 6 месяцев и весит около 2 ГБ.",
	9: "ShouldRetry по политике RetryPolicy решает, перезапускать ли упавший тест: возвращает false, если попытки исчерпаны (attempt >= MaxRetries), и false для тестов с тегом smoke — смоук не перезапускается.",
}

// dialogFormatRe — признак раздела «Источники» со строками вида
// «[N] source · section · id …» (эвристика соблюдения формата).
var dialogFormatRe = regexp.MustCompile(`\[\d+\]\s*\S`)

// dialogFormatOK проверяет структурированный ответ: разделы «Источники» и
// «Цитаты» + хотя бы одна ссылка [N] в источниках.
func dialogFormatOK(answer string) bool {
	low := strings.ToLower(answer)
	i, j := strings.Index(low, "источники"), strings.Index(low, "цитаты")
	if i < 0 || j < 0 {
		return false
	}
	return dialogFormatRe.MatchString(answer[minInt(i, j):])
}

// dialogDontKnow — ответ начинается с «не знаю» (ловушка отработана).
func dialogDontKnow(answer string) bool {
	a := strings.ToLower(strings.TrimSpace(answer))
	a = strings.TrimPrefix(a, "*")
	return strings.HasPrefix(a, "не знаю") || strings.HasPrefix(a, "не знаю,")
}

// dialogRunQuestion — вопрос теста: текст, флаг ловушки, эталон.
type dialogRunQuestion struct {
	Question string
	Trap     bool
	Expected string
}

// dialogQuestions собирает набор теста: 10 явных вопросов диалога (эталон из
// dialogGold) + вопросы-ловушки из ragQuiz (эталон — правильное поведение).
func dialogQuestions() []dialogRunQuestion {
	qs := make([]dialogRunQuestion, 0, len(dialogChain)+5)
	for i := 0; i < 10 && i < len(dialogChain); i++ {
		qs = append(qs, dialogRunQuestion{
			Question: dialogChain[i].Question,
			Expected: dialogGold[i],
		})
	}
	for _, p := range ragQuiz {
		if p.Level == "ловушка" {
			qs = append(qs, dialogRunQuestion{Question: p.Question, Trap: true, Expected: p.Answer})
		}
	}
	return qs
}

// dialogRunRequest — параметры прогона: бюджеты контекста (A/B для замера
// потерь от урезания) и модель-проверяющий (валидация).
type dialogRunRequest struct {
	Budgets   []int  `json:"budgets"`
	Validator string `json:"validator"`
}

// dialogRunItem — результат одного вопроса при одном бюджете.
type dialogRunItem struct {
	Question  string `json:"question"`
	Trap      bool   `json:"trap,omitempty"`
	Budget    int    `json:"budget_chars"`
	Correct   bool   `json:"correct"`
	Comment   string `json:"comment,omitempty"`
	DontKnow  bool   `json:"dont_know"`
	FormatOK  bool   `json:"format_ok"`
	// AnswerRetries — сколько раз ответ перезапрашивался из-за нарушенного
	// формата (разделы «Источники»/«Цитаты»).
	AnswerRetries int  `json:"answer_retries"`
	Fit           bool `json:"fit"`
	Chunks        int  `json:"chunks"`
	Dropped       int  `json:"dropped,omitempty"`
	Clipped       int  `json:"clipped,omitempty"`
	ContextChars  int  `json:"context_chars"`
	ContextTokens int  `json:"context_tokens"`
	// FormatRetries/NetworkRetries/Calls — ретраи вызова проверяющего.
	FormatRetries  int    `json:"format_retries"`
	NetworkRetries int    `json:"network_retries"`
	Calls          int    `json:"calls"`
	AnswerMS       int64  `json:"answer_ms"`
	ValidateMS     int64  `json:"validate_ms"`
	Error          string `json:"error,omitempty"`
	Answer         string `json:"answer,omitempty"` // полный ответ для разбора формата
}

// dialogRunSummary — сводка по одному бюджету.
type dialogRunSummary struct {
	Total          int   `json:"total"`
	Correct        int   `json:"correct"`
	DontKnowTraps  int   `json:"dontknow_traps"`  // ловушек отработано «не знаю»
	Fabricated     int   `json:"fabricated"`      // ловушек, где модель сочинила
	FormatOK       int   `json:"format_ok"`       // ответов с «Источники/Цитаты»
	AnswerRetries  int   `json:"answer_retries"`  // перезапросов ответа (формат)
	FormatRetries  int   `json:"format_retries"`  // форматных ретраев валидации
	NetworkRetries int   `json:"network_retries"` // сетевых ретраев валидации
	AvgAnswerMS    int64 `json:"avg_answer_ms"`
	TimeMS         int64 `json:"time_ms"`
}

// dialogRunResult — прогон одного бюджета.
type dialogRunResult struct {
	BudgetChars int              `json:"budget_chars"`
	Items       []dialogRunItem  `json:"items"`
	Summary     dialogRunSummary `json:"summary"`
}

// handleDialogRun (POST /api/dialogrun) — прогон диалог-теста. Блокирует
// слот генерации на весь прогон (как quizrun); история чата не трогается.
func (s *Server) handleDialogRun(w http.ResponseWriter, r *http.Request) {
	var req dialogRunRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		http.Error(w, "Некорректное тело запроса (ожидается JSON): "+err.Error(), http.StatusBadRequest)
		return
	}
	budgets := req.Budgets
	if len(budgets) == 0 {
		budgets = []int{s.cfg.RagMaxChars}
	}
	if len(budgets) > 4 {
		http.Error(w, "Не больше 4 бюджетов за прогон", http.StatusBadRequest)
		return
	}
	validator := strings.TrimSpace(req.Validator)
	if validator == "" {
		validator = s.currentModel()
	}
	if s.clientFor(validator) == nil {
		http.Error(w, "Неизвестная модель проверяющего: "+validator, http.StatusBadRequest)
		return
	}

	questions := dialogQuestions()
	runs := make([]dialogRunResult, 0, len(budgets))
	for _, budget := range budgets {
		if budget <= 0 {
			budget = s.cfg.RagMaxChars
		}
		runs = append(runs, s.dialogRunBudget(r.Context(), questions, budget, validator))
	}
	writeJSON(w, map[string]any{"runs": runs})
}

// truncateRunesQ — короткая подпись вопроса для лога (по рунам, с многоточием).
func truncateRunesQ(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n]) + "…"
}

// dialogRunBudget — прогон всех вопросов при одном бюджете контекста.
func (s *Server) dialogRunBudget(ctx context.Context, questions []dialogRunQuestion, budget int, validator string) dialogRunResult {
	res := dialogRunResult{BudgetChars: budget, Items: make([]dialogRunItem, 0, len(questions))}
	start := time.Now()
	noRewrite, noHistory := false, 0
	for _, q := range questions {
		item := dialogRunItem{Question: q.Question, Trap: q.Trap, Budget: budget}

		s.genCh <- struct{}{}
		augStart := time.Now()
		augmented, info := s.ragAugment(ctx, q.Question, nil, ragOverrides{
			Rewrite: &noRewrite, History: &noHistory, MaxChars: &budget,
		})
		// Статистика контекста из «Деталей» поиска.
		if m, ok := info["context"].(indexer.ContextStats); ok {
			item.Chunks, item.Dropped, item.Clipped = m.Chunks, m.Dropped, m.Clipped
			item.ContextChars, item.ContextTokens, item.Fit = m.ContextChars, m.ContextTokens, m.Fit
		} else if n, ok := info["chunks"].(int); ok {
			item.Chunks = n
		}
		// Ловушка без чанков: модель должна ответить «не знаю» (NoAnswerPrompt).
		messages := make([]api.Message, 0, 2)
		if s.cfg.System != "" {
			messages = append(messages, api.SystemMessage(s.cfg.System))
		}
		messages = append(messages, api.UserMessage(augmented))

		model := s.currentModel()
		answer, err := s.clientFor(model).Chat(ctx, model, messages, s.defaultMaxTokens())
		item.AnswerMS = time.Since(augStart).Milliseconds()
		if err != nil {
			item.Error = "чат: " + err.Error()
			res.Items = append(res.Items, item)
			<-s.genCh
			continue
		}
		// Форматный ретрай: если разделов «Источники»/«Цитаты» нет — один
		// перезапрос с обратной связью (как chatJSONWithRetry, но для текста).
		if !dialogFormatOK(answer) {
			retry := append(append([]api.Message{}, messages...),
				api.AssistantMessage(answer),
				api.UserMessage("Твой ответ не содержит обязательных разделов «Источники» (строки вида «[N] source · section · id …») и «Цитаты» (1–3 дословных фрагмента с пометкой [N]). Повтори ответ полностью, соблюдая структуру: «Ответ», «Источники», «Цитаты»."),
			)
			if a2, err2 := s.clientFor(model).Chat(ctx, model, retry, s.defaultMaxTokens()); err2 == nil && dialogFormatOK(a2) {
				answer = a2
				item.AnswerRetries++
			}
		}
		item.Answer = answer
		item.FormatOK = dialogFormatOK(answer)
		item.DontKnow = dialogDontKnow(answer)
		<-s.genCh

		if q.Trap {
			if item.DontKnow {
				item.Correct = true // правильное поведение на ловушке
			}
		} else {
			vStart := time.Now()
			correct, comment, stats, verr := s.validateAnswerWith(ctx, validator, answer, q.Expected)
			item.ValidateMS = time.Since(vStart).Milliseconds()
			item.Correct, item.Comment = correct, comment
			item.Calls, item.FormatRetries, item.NetworkRetries = stats.Calls, stats.FormatRetries, stats.NetworkRetries
			if verr != nil {
				item.Error = "валидация: " + verr.Error()
			}
		}
		log.Printf("dialogrun: бюджет %d [%s]: correct=%v format=%v dontknow=%v retries=%d (%.1f мин)",
			budget, truncateRunesQ(q.Question, 40), item.Correct, item.FormatOK, item.DontKnow, item.AnswerRetries, time.Since(start).Minutes())
		res.Items = append(res.Items, item)
	}
	res.Summary = dialogSummarize(res.Items, time.Since(start))
	return res
}

// dialogSummarize — сводка по списку элементов одного бюджета.
func dialogSummarize(items []dialogRunItem, elapsed time.Duration) dialogRunSummary {
	var sum dialogRunSummary
	sum.Total = len(items)
	sum.TimeMS = elapsed.Milliseconds()
	var answerMS int64
	for _, it := range items {
		if it.Error != "" && it.Answer == "" {
			continue // ответ не получен — не считаем ни верным, ни неверным
		}
		if it.Correct {
			sum.Correct++
		}
		if it.Trap {
			if it.DontKnow {
				sum.DontKnowTraps++
			} else {
				sum.Fabricated++
			}
		}
		if it.FormatOK {
			sum.FormatOK++
		}
		sum.AnswerRetries += it.AnswerRetries
		sum.FormatRetries += it.FormatRetries
		sum.NetworkRetries += it.NetworkRetries
		answerMS += it.AnswerMS
	}
	if n := len(items); n > 0 {
		sum.AvgAnswerMS = answerMS / int64(n)
	}
	return sum
}
