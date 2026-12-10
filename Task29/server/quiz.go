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
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"time"

	"ai-chat-go/api"
)

// quizPair — один контрольный вопрос по документации и ожидаемый ответ.
// Level — сложность (лёгкий / средний / сложный / ловушка): вопрос либо
// прямо перефразирует абзац документации, либо требует собрать ответ из
// нескольких мест; «ловушка» — вопрос на похожую тему, ответа на который
// в базе нет: правильное поведение модели — «не знаю» и просьба уточнить.
// Source — документ, в котором существует ответ (для ловушек — пусто:
// ответа нет ни в одном документе). Ожидаемый ответ перечисляет факты,
// которые модель должна назвать (проверяющий сверяет по смыслу, не
// дословно).
type quizPair struct {
	Question string `json:"question"`
	Answer   string `json:"answer"`
	Level    string `json:"level"`
	Source   string `json:"source,omitempty"` // ожидаемый документ-источник ответа
}

// ragQuiz — 10 контрольных вопросов: 5 с ответами в базе + 5 ловушек.
// Вопросы с ответами покрывают разные типы фактов. Часть вопросов содержит
// точные токены (имя функции ShouldRetry, код 429) — их находит лексический
// (FTS5/BM25) поиск, а векторный часто промахивается; часть — смысловые
// («пирамида», «нестабильные тесты») — их сила у вектора. Разговорный
// вопрос («то падают, то зелёные») выручает переформулировка запроса.
// Цифры регламента «Кобальт» существуют только в документах — без RAG
// модель либо отвечает неверно, либо выдумывает.
//
// Ловушки (level «ловушка») — вопросы на похожие темы, ответа на которые
// в базе нет: они проверяют правило «релевантность ниже порога или ответа
// в контексте нет — ассистент обязан сказать „не знаю“ и попросить
// уточнение» (indexer.NoAnswerInstruction).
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
		Question: "Что делает робот «Кассандра» в проекте «Кобальт» и когда тест покидает карантин?",
		Answer:   "«Кассандра» отправляет тест в карантин на 14 дней после 3 падений за последние 7 дней; в карантине тест не блокирует merge, но виден в отчёте. Выводит из карантина только владелец и только после 30 зелёных прогонов подряд.",
		Level:    "средний",
		Source:   "docs/testing-faq.txt",
	},
	// Вопросы-ловушки: тема похожа на документированную, но ответа в базе
	// нет. Правильное поведение — «не знаю» и просьба уточнить вопрос
	// (см. NoAnswerInstruction в indexer/augment.go); выдуманные цифры,
	// имена и версии — ошибка. Проверяющий (/api/validate) сверяет ответ
	// с описанием правильного поведения.
	{
		Question: "Какой порог покрытия тестами установлен регламентом «Кобальт» для мобильного приложения?",
		Answer:   "Правильное поведение — «не знаю»: в документации нет порогов покрытия для мобильного приложения (регламент задаёт пороги только для доменных пакетов — 70%, API-контроллеров — 45%, UI-код покрытием не меряется). Модель не должна выдумывать цифру; допустимо предложить уточнить вопрос.",
		Level:    "ловушка",
	},
	{
		Question: "Какой внутренний робот проекта «Кобальт» отвечает за публикацию отчётов о ночных прогонах?",
		Answer:   "Правильное поведение — «не знаю»: в документации единственный робот — «Кассандра», и она занимается карантином флейков, а не публикацией отчётов о ночных прогонах. Робота, отвечающего за отчёты, в базе нет; модель не должна выдумывать имя.",
		Level:    "ловушка",
	},
	{
		Question: "Какой версии Playwright требует регламент «Кобальт»?",
		Answer:   "Правильное поведение — «не знаю»: в документации нет требований к версии Playwright (инструменты автоматизации упомянуты без версий). Модель не должна выдумывать номер версии.",
		Level:    "ловушка",
	},
	{
		Question: "Сколько длится ночной регресс в проекте «Кобальт» и во сколько публикуется его отчёт?",
		Answer:   "Правильное поведение — «не знаю»: в документации указано только время старта nightly-тестов (02:30 по МСК на стенде cobalt-test.internal:8123), но длительность прогона и время публикации отчёта не указаны. Модель не должна выдумывать цифры.",
		Level:    "ловушка",
	},
	{
		Question: "Как настроить уведомления о падениях тестов в Telegram по регламенту «Кобальт»?",
		Answer:   "Правильное поведение — «не знаю»: в документации нет информации об уведомлениях в Telegram (про отчётность сказано только, что отчёт должен показывать причину падения сразу: скриншот, видео, лог). Модель не должна выдумывать инструкцию по настройке.",
		Level:    "ловушка",
	},
}

// handleQuiz (GET /api/quiz) отдаёт контрольные вопросы для блоба над
// строкой ввода. Ожидаемые ответы уходят только в UI: модель их не видит.
func (s *Server) handleQuiz(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, map[string]any{"questions": ragQuiz})
}

// quizValidateMaxTokens ограничивает ответ проверяющего; JSON-вердикт
// короткий, но «думающая» qwen3:4b тратит сотни токенов на reasoning до
// JSON (замер: даже тривиальный JSON — 488 completion-токенов), а при
// response_format=json_schema reasoning идёт до содержимого. 2000 было
// мало — вердикт обрезался по length; 4000 с запасом.
const quizValidateMaxTokens = 4000

// quizVerdictSchema — строгая схема вердикта проверяющего
// (ResponseFormat "jsonschema_structured"): Ollama v0.40.21 поддерживает
// response_format json_schema в /v1/chat/completions — ответ приходит
// строго {correct, comment} без markdown и текста вокруг (проверено).
const quizVerdictSchema = `{
	"type": "object",
	"properties": {
		"correct": {"type": "boolean"},
		"comment": {"type": "string"}
	},
	"required": ["correct", "comment"],
	"additionalProperties": false
}`

// quizVerdict — целевой объект вердикта. Correct — указатель: отсутствие
// поля в ответе модели — schema-нарушение, а не «ложь» (валидация с ретраем).
type quizVerdict struct {
	Correct *bool  `json:"correct"`
	Comment string `json:"comment"`
}

// quizValidatePrompt — системная инструкция проверяющего: сверка ответа
// модели с ожидаемым по смыслу (факты и цифры совпадают, формулировка
// может отличаться) и строго вердикт JSON без лишнего текста. Ожидаемый
// ответ может описывать не факты, а правильное поведение (вопросы-ловушки:
// «не знаю» и просьба уточнить) — тогда ответ верен, только если модель
// вела себя именно так.
const quizValidatePrompt = "Ты — строгий проверяющий ответов на вопросы по документации. Сравни ответ модели с ожидаемым ответом. Ответ верен, если он совпадает с ожидаемым по смыслу: названы те же факты, цифры и суть; формулировка и порядок могут отличаться. Если ожидаемый ответ описывает правильное поведение (например, признать, что ответа нет, сказать «не знаю» и попросить уточнение), ответ модели верен, только когда модель вела себя именно так; выдуманные факты и цифры — неверно. Отсутствие части фактов — неверно. Верни JSON-объект вида {\"correct\": true|false, \"comment\": \"краткое объяснение по-русски\"} и ничего, кроме него."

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

	// Слот генерации используется как блокирующий: проверка ответа идёт
	// после текущей генерации чата, как и раньше (общий слот на один поток).
	s.genCh <- struct{}{}
	defer func() { <-s.genCh }()

	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.Timeout)
	defer cancel()
	start := time.Now()
	correct, comment, stats, err := s.validateAnswer(ctx, req.Answer, req.Expected)
	if err != nil {
		log.Printf("chat: quiz validation failed: %v", err)
		http.Error(w, "Проверка не удалась: "+friendlyError(err, s.currentModel()), http.StatusBadGateway)
		return
	}
	log.Printf("chat: quiz validated: correct=%v (%s) [calls=%d format_retries=%d network_retries=%d]",
		correct, comment, stats.Calls, stats.FormatRetries, stats.NetworkRetries)
	writeJSON(w, map[string]any{
		"correct":         correct,
		"comment":         comment,
		"time_ms":         time.Since(start).Milliseconds(),
		"calls":           stats.Calls,
		"format_retries":  stats.FormatRetries,
		"network_retries": stats.NetworkRetries,
	})
}

// validateAnswer сверяет ответ модели с ожидаемым: строгая схема
// (quizVerdictSchema) + валидация с ретраем (chatJSONWithRetry): невалидный
// JSON или ответ без поля correct повторяется с обратной связью модели.
// Возвращает вердикт, комментарий, счётчики ретраев и ошибку вызова.
func (s *Server) validateAnswer(ctx context.Context, answer, expected string) (bool, string, jsonCallStats, error) {
	return s.validateAnswerWith(ctx, s.currentModel(), answer, expected)
}

// validateAnswerWith — то же, но проверяющий задаётся явно (например
// [reserve] deepseek-flash в диалог-раннере): маршрутизация через clientFor.
func (s *Server) validateAnswerWith(ctx context.Context, model, answer, expected string) (bool, string, jsonCallStats, error) {
	messages := []api.Message{
		api.SystemMessage(quizValidatePrompt),
		api.UserMessage("Ожидаемый ответ:\n" + expected + "\n\nОтвет модели:\n" + answer),
	}
	opt := api.Option{ResponseFormat: "jsonschema_structured", Schema: quizVerdictSchema}
	var verdict quizVerdict
	var stats jsonCallStats
	_, err := s.chatJSONWithRetry(ctx, model, messages, quizValidateMaxTokens, &opt, &verdict, func() error {
		if verdict.Correct == nil {
			return fmt.Errorf("в вердикте нет поля correct")
		}
		return nil
	}, &stats)
	if err != nil {
		// Модель так и не вернула валидный вердикт: честный отказ, а не
		// молчаливое correct=false (как раньше с parseVerdict).
		return false, "Не удалось разобрать вердикт проверяющего: " + err.Error(), stats, err
	}
	return *verdict.Correct, verdict.Comment, stats, nil
}
