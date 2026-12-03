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
// нескольких мест. Ожидаемый ответ перечисляет факты, которые модель
// должна назвать (проверяющий сверяет по смыслу, не дословно).
type quizPair struct {
	Question string `json:"question"`
	Answer   string `json:"answer"`
	Level    string `json:"level"`
}

// ragQuiz — контрольные вопросы по документам из docs/. Уровни:
// «лёгкий» — факт из одного абзаца; «средний» — факт с деталями/цифрами;
// «сложный» — ответ собирается из нескольких разделов документа.
// Часть вопросов — про внутренний регламент «Кобальт» (раздел 15
// docs/README.md): его цифры и имена существуют только в документах,
// поэтому без RAG модель либо отвечает неверно, либо выдумывает — так
// наглядно видна польза автоподмешивания контекста.
var ragQuiz = []quizPair{
	{
		Question: "Что такое паттерн AAA в автотестах и из каких шагов он состоит?",
		Answer:   "AAA — Arrange, Act, Assert: подготовить окружение и данные, выполнить действие, проверить результат. Тест читается по трём частям, а assertions проверяют один сценарий.",
		Level:    "лёгкий",
	},
	{
		Question: "Перечисли виды тестовых дублёров из руководства и скажи, чем mock отличается от stub.",
		Answer:   "Пять видов: Dummy (заполняет параметр, не используется), Stub (отдаёт заранее заданный ответ), Spy (запоминает вызовы), Mock (ожидает конкретных вызовов и падает при расхождении), Fake (рабочая упрощённая реализация, например in-memory база). Stub просто отдаёт ответ, Mock проверяет взаимодействия.",
		Level:    "лёгкий",
	},
	{
		Question: "Какой порог покрытия установлен внутренним регламентом проекта «Кобальт» для доменных пакетов, API-контроллеров и UI-кода?",
		Answer:   "Регламент «Кобальт»: доменные пакеты — не ниже 70%, слой API-контроллеров — не ниже 45%, UI-код покрытием не меряется. Цифры регламента не отменяют правило «покрытие — метрика достижимости кода тестами, а не качества проверок».",
		Level:    "средний",
	},
	{
		Question: "Что происходит с тестом, который упал три раза за последние 7 дней, по регламенту проекта «Кобальт»?",
		Answer:   "Робот «Кассандра» отправляет тест в карантин на 14 дней (порог — 3 падения за 7 дней); в карантине тест не блокирует merge, но виден в отчёте. Из карантина тест выводит только владелец и только после 30 зелёных прогонов подряд.",
		Level:    "средний",
	},
	{
		Question: "Чем нагрузочное тестирование отличается от стрессового?",
		Answer:   "Нагрузочное проверяет систему под ожидаемым и пиковым трафиком (время ответа, доля ошибок, пропускная способность на целевых профилях). Стрессовое ищет предел: нагрузка растёт до деградации, чтобы понять, где система ломается и восстанавливается ли она после снятия нагрузки. Оба вида требуют мониторинга.",
		Level:    "средний",
	},
	{
		Question: "Поле «возраст» допускает значения 18–60. Какие тесты нужны по технике граничных значений?",
		Answer:   "Пять классов: ниже границы — 17, 0, -1 (отказ); нижняя граница — 18 (успех); корректный класс — 35 (успех); верхняя граница — 60 (успех); выше границы — 61, 200, 9999 (отказ). Особое внимание границам классов: 18 и 60.",
		Level:    "сложный",
	},
	{
		Question: "По регламенту проекта «Кобальт»: какие теги прогонов есть у тестов, когда они запускаются и что с PR без зелёного smoke?",
		Answer:   "Три тега: @smoke — тесты до 90 секунд, на каждый коммит в CI (пайплайн cobalt-ci-01); @nightly — тесты дольше 45 секунд, в 02:30 по МСК на стенде cobalt-test.internal:8123; @manual — миграционные и разрушающие проверки, только вручную. PR без зелёного @smoke не принимается; изменения тестового кода больше 200 строк требуют двух согласований: владельца теста и тест-архитектора.",
		Level:    "сложный",
	},
	{
		Question: "Мокировать базу данных в тестах или использовать настоящую?",
		Answer:   "Для юнит-тестов логики база не нужна: репозиторий прячется за интерфейсом и мокируется. Интеграционные тесты хранилища гоняются против настоящей СУБД в контейнере — in-memory подмены ведут себя иначе в деталях транзакций и типов. Изоляция — транзакционный откат или отдельная схема на тест. Правило: мокировать то, чем владеете (свои интерфейсы), а не драйвер чужой библиотеки.",
		Level:    "сложный",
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
