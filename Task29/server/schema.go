// Надёжность формата ответа (Task28): вызов модели с JSON-целью, строгой
// схемой и валидацией с ретраем. Модель (особенно «думающая» qwen3:4b)
// может вернуть не JSON, JSON в markdown-блоке или объект без обязательных
// полей — вместо молчаливой деградации ответ перепроверяется и запрос
// повторяется с обратной связью: модели показывают её неверный ответ и
// требуют валидный JSON. Ретраи форматные считаются отдельно от сетевых.
package server

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"ai-chat-go/api"
)

// jsonFormatRetryAttempts — сколько раз запрос повторяется из-за
// невалидного формата (сверх первой попытки). Сетевые сбои ретраит
// chatWithRetryCount отдельно (chatRetryAttempts).
const jsonFormatRetryAttempts = 2

// jsonCallStats — счётчики вызова с валидацией: Calls — всего обращений
// к модели; FormatRetries — повторы из-за невалидного JSON/схемы;
// NetworkRetries — повторы из-за временных сетевых сбоев.
type jsonCallStats struct {
	Calls          int `json:"calls"`
	FormatRetries  int `json:"format_retries"`
	NetworkRetries int `json:"network_retries"`
}

// jsonFormatFeedback — обратная связь модели при невалидном ответе: %s —
// усечённый фрагмент её предыдущего ответа.
const jsonFormatFeedback = "Твой предыдущий ответ не является корректным JSON-объектом, соответствующим требуемой схеме. Фрагмент ответа: «%s». " +
	"Верни в следующем сообщении только валидный JSON-объект по схеме: без пояснений, без markdown-блоков и без какого-либо текста вокруг."

// extractJSONObject ищет в ответе модели первый сбалансированный {...}
// (с учётом строк и экранирования) и возвращает его как json.RawMessage.
// Модели заворачивают JSON в текст или ```-блоки даже под format-требованием.
func extractJSONObject(answer string) (json.RawMessage, bool) {
	start := strings.Index(answer, "{")
	if start < 0 {
		return nil, false
	}
	depth := 0
	inString := false
	escaped := false
	for i := start; i < len(answer); i++ {
		c := answer[i]
		if inString {
			switch {
			case escaped:
				escaped = false
			case c == '\\':
				escaped = true
			case c == '"':
				inString = false
			}
			continue
		}
		switch c {
		case '"':
			inString = true
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				raw := json.RawMessage(answer[start : i+1])
				if json.Valid(raw) {
					return raw, true
				}
				return nil, false
			}
		}
	}
	return nil, false
}

// chatJSONWithRetry вызывает модель и разбирает ответ в target; при
// невалидном JSON или провале валидации validate — до
// jsonFormatRetryAttempts повторов с обратной связью (ошибочный ответ
// возвращается модели с требованием исправить). opt — формат ответа
// ("json" или "jsonschema_structured" со Schema); nil — без format.
// Сетевые сбои ретраируются внутри chatWithRetryCount и считаются
// в stats.NetworkRetries. Возвращается сырой ответ последней попытки.
// Ошибка — только если формат так и не стал валидным или модель недоступна.
func (s *Server) chatJSONWithRetry(ctx context.Context, model string, msgs []api.Message, maxTokens int, opt *api.Option, target any, validate func() error, stats *jsonCallStats) (string, error) {
	if stats == nil {
		stats = &jsonCallStats{}
	}
	messages := append([]api.Message(nil), msgs...)
	var lastAnswer string
	var lastErr error
	for attempt := 0; ; attempt++ {
		var opts []api.Option
		if opt != nil {
			opts = append(opts, *opt)
		}
		ans, err := s.chatWithRetryCount(ctx, model, messages, maxTokens, &stats.NetworkRetries, opts...)
		if err != nil {
			return lastAnswer, err
		}
		stats.Calls++
		lastAnswer = ans
		if raw, ok := extractJSONObject(ans); ok {
			if uerr := json.Unmarshal(raw, target); uerr == nil {
				lastErr = nil
				if validate == nil {
					return ans, nil
				}
				if verr := validate(); verr == nil {
					return ans, nil
				} else {
					lastErr = verr
				}
			} else {
				lastErr = uerr
			}
		} else if lastErr == nil {
			lastErr = fmt.Errorf("в ответе нет валидного JSON-объекта")
		}
		if attempt >= jsonFormatRetryAttempts {
			return lastAnswer, fmt.Errorf("модель не вернула валидный JSON за %d попыток: %v", attempt+1, lastErr)
		}
		stats.FormatRetries++
		fragment := lastAnswer
		if len(fragment) > 200 {
			fragment = fragment[:200] + "…"
		}
		messages = append(messages,
			api.AssistantMessage(lastAnswer),
			api.UserMessage(fmt.Sprintf(jsonFormatFeedback, fragment)),
		)
	}
}
