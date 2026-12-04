// Блоб-набор контрольных вопросов по документам docs/ с валидацией ответов.
// GET /api/quiz отдаёт список «вопрос — ожидаемый ответ» для блоба над
// строкой ввода; POST /api/validate сверяет ответ модели с ожидаемым
// отдельным запросом к модели. Ожидаемые ответы в модель не отправляются
// и на диалог не влияют — они нужны только для сравнения качества ответов
// с RAG и без него.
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
)

// quizPair — один контрольный вопрос по документации и ожидаемый ответ.
// Level — сложность (лёгкий / средний / сложный): вопрос либо прямо
// перефразирует абзац документации, либо требует собрать ответ из
// нескольких мест. Source — документ, в котором существует ответ: по нему
// «Анализ ответов» считает, попал ли нужный чанк в выдачу и сколько
// мусорных чанков осталось в контексте. Ожидаемый ответ перечисляет
// факты, которые модель должна назвать (проверяющий сверяет по смыслу,
// не дословно).
type quizPair struct {
	Question string `json:"question"`
	Answer   string `json:"answer"`
	Level    string `json:"level"`
	Source   string `json:"source"` // ожидаемый документ-источник ответа
}

// ragQuiz — 10 контрольных вопросов, покрывающих все варианты поиска и их
// комбинации. Часть вопросов содержит точные токены (имена функций
// ShouldRetry/BuildPairwise/MutationScore, коды 409/429, идентификатор
// cobalt-ci-01, версия 2.4.1) — их находит лексический (FTS5/BM25) поиск,
// а векторный часто промахивается; часть — смысловые («пирамида»,
// «нестабильные тесты») — их сила у вектора. Разговорные вопросы
// («то падают, то зелёные») выручает переформулировка запроса. Цифры
// регламента «Кобальт» существуют только в документах — без RAG модель
// либо отвечает неверно, либо выдумывает.
var ragQuiz = []quizPair{
	{
		Question: "Что такое пирамида тестирования и какие уровни тестов в неё входят?",
		Answer:   "Пирамида — модель распределения тестов по уровням: в основе модульные (unit, ~70%, миллисекунды, дешёвые), выше интеграционные (~20%, секунды), на вершине сквозные E2E (~10%, минуты, дорогие). Антипаттерн — перевёрнутая пирамида.",
		Level:    "лёгкий",
		Source:   "docs/README.md",
	},
	{
		Question: "Что делает функция ShouldRetry в учебном коде и когда она запрещает перезапуск теста?",
		Answer:   "ShouldRetry по политике RetryPolicy решает, перезапускать ли упавший тест: возвращает false, если попытки исчерпаны (attempt >= MaxRetries), и false для тестов с тегом smoke — смоук не перезапускается.",
		Level:    "средний",
		Source:   "docs/test_automation_examples.go",
	},
	{
		Question: "Какой HTTP-код вернёт API при превышении лимита запросов и как этот код объяснён в матрице статус-кодов?",
		Answer:   "429 — rate limit (превышение лимита запросов).",
		Level:    "средний",
		Source:   "docs/README.md",
	},
	{
		Question: "Почему тесты «то падают, то зелёные» и что делать при нестабильности?",
		Answer:   "Нестабильность (flaky) помечают и изолируют (не блокирует merge, попадает в карантин); на каждый flaky-тест заводят задачу в тот же спринт и ищут корневую причину — чаще всего ожидания через задержки, общие данные, зависимость от порядка, сетевые тайминги и время. Сон заменяют явными ожиданиями состояния, общие фикстуры разводят, данные создаются на тест и удаляются. Ретраи — обезболивающее, а не лечение: если тест зелёный со второго раза, он всё ещё красный с точки зрения доверия.",
		Level:    "средний",
		Source:   "docs/testing-faq.txt",
	},
	{
		Question: "Чем нагрузочное тестирование отличается от стрессового?",
		Answer:   "Нагрузочное проверяет систему под ожидаемым и пиковым трафиком: фиксируются время ответа, доля ошибок, пропускная способность на целевых профилях. Стрессовое ищет предел: нагрузка растёт до деградации, чтобы понять, где и как система ломается и восстанавливается ли она после снятия нагрузки. Оба требуют мониторинга — без метрик приложения и инфраструктуры видно только «стало медленно», но не узкое место.",
		Level:    "средний",
		Source:   "docs/testing-faq.txt",
	},
	{
		Question: "Что делает робот «Кассандра» в проекте «Кобальт» и когда тест покидает карантин?",
		Answer:   "«Кассандра» отправляет тест в карантин на 14 дней после 3 падений за последние 7 дней; в карантине тест не блокирует merge, но виден в отчёте. Выводит из карантина только владелец и только после 30 зелёных прогонов подряд.",
		Level:    "средний",
		Source:   "docs/testing-faq.txt",
	},
	{
		Question: "Как считается мутационный балл и о чём говорят выжившие мутанты?",
		Answer:   "MutationScore = 100 * убитые / (убитые + выжившие). Выжившие мутанты указывают на слабые ассерты; если после мутаций тесты продолжают проходить — проверки поверхностные.",
		Level:    "средний",
		Source:   "docs/test_automation_examples.go",
	},
	{
		Question: "На каком стенде и во сколько стартуют nightly-тесты по регламенту «Кобальт»?",
		Answer:   "Nightly-тесты стартуют в 02:30 по МСК на стенде cobalt-test.internal:8123.",
		Level:    "лёгкий",
		Source:   "docs/testing-faq.txt",
	},
	{
		Question: "Какие ограничения у UI-тестов в регламенте «Кобальт»?",
		Answer:   "UI-тест ограничен 25 секундами и одним ретраем; UI-код покрытием не меряется.",
		Level:    "средний",
		Source:   "docs/testing-faq.txt",
	},
	{
		Question: "Для чего нужен генератор попарных комбинаций BuildPairwise и какой алгоритм он использует?",
		Answer:   "BuildPairwise формирует набор комбинаций параметров, покрывающий все пары значений (pairwise-тестирование); алгоритм жадный — добавляет комбинации, пока остаются непокрытые пары.",
		Level:    "сложный",
		Source:   "docs/test_automation_examples.go",
	},
}

// handleQuiz (GET /api/quiz) отдаёт контрольные вопросы для блоба над
// строкой ввода. Ожидаемые ответы уходят только в UI: модель их не видит.
func (s *Server) handleQuiz(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, map[string]any{"questions": ragQuiz})
}

// quizValidateMaxTokens ограничивает ответ проверяющего; JSON-вердикт
// короткий, но reasoning-модели могут тратить бюджет на рассуждения.
const quizValidateMaxTokens = 2000

// quizValidatePrompt — системная инструкция проверяющего: сверка ответа
// модели с ожидаемым по смыслу (факты и цифры совпадают, формулировка
// может отличаться) и строго вердикт JSON без лишнего текста.
const quizValidatePrompt = "Ты — строгий проверяющий ответов на вопросы по документации. Сравни ответ модели с ожидаемым ответом. Ответ верен, если он совпадает с ожидаемым по смыслу: названы те же факты, цифры и суть; формулировка и порядок могут отличаться. Отсутствие части фактов — неверно. Верни JSON-объект вида {\"correct\": true|false, \"comment\": \"краткое объяснение по-русски\"} и ничего, кроме него."

// handleValidate (POST /api/validate) сверяет ответ модели с ожидаемым:
// {"answer": "...", "expected": "..."} → {"correct": bool, "comment": "..."}.
// Сверка — отдельный запрос к той же модели под genMu, чтобы не
// пересекаться с идущим чат-обменом.
func (s *Server) handleValidate(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Answer   string `json:"answer"`
		Expected string `json:"expected"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<20)).Decode(&req); err != nil {
		http.Error(w, "Некорректное тело запроса (ожидается JSON): "+err.Error(), http.StatusBadRequest)
		return
	}
	req.Answer = strings.TrimSpace(req.Answer)
	req.Expected = strings.TrimSpace(req.Expected)
	if req.Answer == "" || req.Expected == "" {
		http.Error(w, "Нужны непустые поля answer и expected", http.StatusBadRequest)
		return
	}

	s.genMu.Lock()
	defer s.genMu.Unlock()

	model := s.currentModel()
	messages := []api.Message{
		api.SystemMessage(quizValidatePrompt),
		api.UserMessage("Ожидаемый ответ:\n" + req.Expected + "\n\nОтвет модели:\n" + req.Answer),
	}
	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.Timeout)
	defer cancel()
	start := time.Now()
	answer, err := s.clientFor(model).Chat(ctx, model, messages, quizValidateMaxTokens, api.Option{ResponseFormat: "json"})
	if err != nil {
		log.Printf("chat: quiz validation failed: %v", err)
		http.Error(w, "Проверка не удалась: "+err.Error(), http.StatusBadGateway)
		return
	}
	correct, comment := parseVerdict(answer)
	log.Printf("chat: quiz validated: correct=%v (%s)", correct, comment)
	writeJSON(w, map[string]any{
		"correct": correct,
		"comment": comment,
		"time_ms": time.Since(start).Milliseconds(),
	})
}

// parseVerdict вытаскивает {correct, comment} из ответа модели: модели
// могут обернуть JSON в текст или ```-блок, поэтому ищем первый {...}.
func parseVerdict(answer string) (correct bool, comment string) {
	answer = strings.TrimSpace(answer)
	answer = strings.TrimPrefix(answer, "```json")
	answer = strings.TrimPrefix(answer, "```")
	answer = strings.TrimSuffix(answer, "```")
	start := strings.Index(answer, "{")
	end := strings.LastIndex(answer, "}")
	if start >= 0 && end > start {
		var v struct {
			Correct bool   `json:"correct"`
			Comment string `json:"comment"`
		}
		if err := json.Unmarshal([]byte(answer[start:end+1]), &v); err == nil {
			return v.Correct, v.Comment
		}
	}
	return false, "Не удалось разобрать вердикт проверяющего"
}
