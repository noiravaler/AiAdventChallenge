// Переформулировка запроса: перед поиском модель переписывает вопрос
// пользователя в поисковый запрос. Вопросы «из головы» («а что делать,
// если тесты то падают, то нет?») содержат болтовню, которая уводит
// и векторный, и лексический поиск; переформулировка выносит поисковые
// термины, сохраняя точные имена/коды/номера. Ошибка рерайта (сеть,
// пустой ответ) деградирует к исходному вопросу — поиск не блокируется.
package server

import (
	"context"
	"fmt"
	"strings"
	"time"

	"ai-chat-go/api"
)

// chatRetryAttempts / chatRetryBackoff — ретраи временных сбоев модели
// (429 rate limit, таймауты, обрывы): до 5 попыток с растущей паузой
// 2s, 4s, 8s, 16s, 32s.
const (
	chatRetryAttempts = 5
	chatRetryBackoff  = 2 * time.Second
)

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

// chatWithRetry вызывает модель, повторяя временные сбои до
// chatRetryAttempts раз. Используется служебными запросами (рерайт
// вопроса, сверка ответов), чат-поток работает без этих ретраев.
func (s *Server) chatWithRetry(ctx context.Context, model string, messages []api.Message, maxTokens int, opts ...api.Option) (string, error) {
	return s.chatWithRetryCount(ctx, model, messages, maxTokens, nil, opts...)
}

// chatWithRetryCount — chatWithRetry со счётчиком сетевых ретраев: каждый
// повтор из-за временного сбоя увеличивает *netRetries (nil — не считать).
func (s *Server) chatWithRetryCount(ctx context.Context, model string, messages []api.Message, maxTokens int, netRetries *int, opts ...api.Option) (string, error) {
	var lastErr error
	for attempt := 0; attempt < chatRetryAttempts; attempt++ {
		if attempt > 0 {
			if netRetries != nil {
				*netRetries++
			}
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(retryAfter(chatRetryBackoff, attempt-1)):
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

// rewriteSystem — системный промпт рерайта: короткий поисковый запрос,
// без вежливости и пояснений, точные токены не искажать.
const rewriteSystem = "Ты превращаешь вопросы пользователя в поисковые запросы для гибридного поиска по базе знаний (векторный + полнотекстовый поиск). " +
	"Правила: убери вежливость, обращения и разговорные обороты; оставь ключевые термины и синонимы, по которым документ может быть найден; " +
	"точные имена функций, коды ошибок, номера версий и идентификаторы сохраняй в неизменном виде; " +
	"ответ — одна строка поискового запроса на языке вопроса, без пояснений и кавычек."

// condenseSystem — системный промпт восстановления вопроса из истории
// диалога (condense): последний вопрос пользователя может быть неполным и
// опираться на предыдущие реплики («а как это настроить?», «а в проде
// так же?»). Модель видит хвост диалога и возвращает один самостоятельный
// поисковый запрос — правила рерайта включены в тот же вызов.
const condenseSystem = "Ты готовишь поисковый запрос для гибридного поиска по базе знаний (векторный + полнотекстовый поиск) по диалогу пользователя с ассистентом. " +
	"Последнее сообщение пользователя может быть неполным и опираться на предыдущие реплики («а как это настроить?», «а в проде так же?»): " +
	"восстанови самостоятельный полный вопрос, заменив местоимения и умолчания («это», «он», «тот же») их значением из истории диалога. " +
	"Если вопрос уже самостоятельный — используй его как есть. " +
	"Тема запроса — только последнее сообщение пользователя (продублировано в конце этого сообщения): не подменяй её предыдущими репликами, даже если они похожи по смыслу; " +
	"история служит лишь для раскрытия местоимений и умолчаний. " +
	"Правила: убери вежливость, обращения и разговорные обороты; оставь ключевые термины и синонимы, по которым документ может быть найден; " +
	"точные имена функций, коды ошибок, номера версий и идентификаторы сохраняй в неизменном виде; " +
	"ответ — одна строка поискового запроса на языке вопроса, без пояснений и кавычек."

// condenseReplicaRunes — предел длины одной реплики истории в символах:
// для восстановления вопроса достаточно сути, длинные ответы ассистента
// обрезаются, чтобы не раздувать промпт.
const condenseReplicaRunes = 600

// historyTail — последние maxReplicas реплик диалога (системные сообщения
// пропускаются); текст каждой реплики обрезается до condenseReplicaRunes.
func historyTail(messages []api.Message, maxReplicas int) []api.Message {
	nonSystem := make([]api.Message, 0, len(messages))
	for _, m := range messages {
		if m.Role == "system" {
			continue
		}
		nonSystem = append(nonSystem, m)
	}
	if maxReplicas > 0 && len(nonSystem) > maxReplicas {
		nonSystem = nonSystem[len(nonSystem)-maxReplicas:]
	}
	out := make([]api.Message, 0, len(nonSystem))
	for _, m := range nonSystem {
		r := []rune(m.Content)
		if len(r) > condenseReplicaRunes {
			r = append(r[:condenseReplicaRunes:condenseReplicaRunes], '…')
		}
		out = append(out, api.Message{Role: m.Role, Content: string(r)})
	}
	return out
}

// rewriteQuery переписывает question в поисковый запрос моделью по умолчанию.
func (s *Server) rewriteQuery(ctx context.Context, question string) (string, error) {
	return s.rewriteQueryModel(ctx, question, "")
}

// rewriteMaxTokens — лимит токенов служебного вызова рерайта/condense.
// Велик не ради длины ответа (ответ — одна строка): reasoning-модели
// тратят бюджет на размышления, и при нехватке бюджет сгорает, а видимый
// ответ приходит пустым (finish_reason=length). 2000 не хватало: после
// переключения провайдера на reasoning-модель (deepseek-flash) condense
// с большим хвостом истории регулярно сгорал, рерайт пропускался и поиск
// шёл по сырому вопросу. 8000 даёт запас на размышления; на длину ответа
// не влияет — cleanQueryAnswer всё равно оставляет одну строку.
const rewriteMaxTokens = 8000

// queryFromModel — вызов модели рерайта/condense с одним повтором при
// пустом ответе: reasoning-модель может израсходовать весь токенный бюджет
// на размышления и вернуть пустой контент; повтор обычно даёт текст.
// Ошибки вызова здесь не повторяются — временные уже ретраит chatWithRetry.
func (s *Server) queryFromModel(ctx context.Context, model string, msgs []api.Message) (string, error) {
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		ans, err := s.chatWithRetry(ctx, model, msgs, rewriteMaxTokens)
		if err != nil {
			return "", fmt.Errorf("модель рерайта: %w", err)
		}
		q, err := cleanQueryAnswer(ans)
		if err == nil {
			return q, nil
		}
		lastErr = err // пустой ответ — пробуем ещё раз
	}
	// Причина последнего обрыва помогает сразу понять род пустого ответа:
	// length = бюджет сгорел на размышлениях reasoning-модели.
	if fr := s.clientFor(model).LastFinishReason(); fr != "" {
		return "", fmt.Errorf("%w (finish_reason=%s)", lastErr, fr)
	}
	return "", lastErr
}

// rewriteQueryModel переписывает question в поисковый запрос. model — явная
// модель (пусто → AI_REWRITE_MODEL, иначе основная). Временные сбои (429,
// таймаут, обрыв связи) повторяются — ретраи в chatWithRetry. Ответ
// чистится: обрезка, снятие парных кавычек; пустой результат — ошибка
// (один повтор, см. queryFromModel).
func (s *Server) rewriteQueryModel(ctx context.Context, question, model string) (string, error) {
	if model == "" {
		model = s.cfg.RewriteModel
	}
	if model == "" {
		model = s.cfg.Model
	}
	return s.queryFromModel(ctx, model, []api.Message{
		api.SystemMessage(rewriteSystem),
		api.UserMessage(question),
	})
}

// condenseQuery восстанавливает полный самостоятельный вопрос из истории
// диалога и переформулирует его в поисковый запрос — один вызов модели
// (ступень condense). history — реплики диалога ДО нового вопроса (без
// него); replicas — сколько последних реплик показывать модели. Ретраи
// временных сбоев — в chatWithRetry; ошибка деградирует к исходному
// вопросу (решает вызывающий, см. ragRetrieve).
func (s *Server) condenseQuery(ctx context.Context, question string, history []api.Message, replicas int) (string, error) {
	model := s.cfg.RewriteModel
	if model == "" {
		model = s.cfg.Model
	}
	tail := historyTail(history, replicas)
	msgs := make([]api.Message, 0, len(tail)+2)
	// Вопрос дублируется в системном сообщении: одной строки «тема — только
	// последнее сообщение» модели оказалась недостаточно — когда история
	// заканчивается обменом на похожую тему, condense периодически
	// подменял тему вопроса темой хвоста истории, и поиск шёл мимо.
	sys := condenseSystem + "\n\nПоследнее сообщение пользователя: «" + strings.TrimSpace(question) + "»"
	msgs = append(msgs, api.SystemMessage(sys))
	msgs = append(msgs, tail...)
	msgs = append(msgs, api.UserMessage(question))
	return s.queryFromModel(ctx, model, msgs)
}

// cleanQueryAnswer чистит ответ модели-рерайта: обрезка, снятие парных
// кавычек, склейка многострочного ответа в одну строку (поиск идёт одной
// строкой). Пустой результат — ошибка.
func cleanQueryAnswer(ans string) (string, error) {
	q := strings.TrimSpace(ans)
	// Модели любят заворачивать ответ в кавычки — снимаем парные.
	if len(q) >= 2 && (q[0] == '"' && q[len(q)-1] == '"' || q[0] == '«' && q[len(q)-1] == '»') {
		q = strings.TrimSpace(q[1 : len(q)-1])
	}
	q = strings.Join(strings.Fields(q), " ")
	if q == "" {
		return "", fmt.Errorf("пустой ответ рерайта")
	}
	return q, nil
}
