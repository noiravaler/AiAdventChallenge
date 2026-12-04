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
	var lastErr error
	for attempt := 0; attempt < chatRetryAttempts; attempt++ {
		if attempt > 0 {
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

// rewriteQuery переписывает question в поисковый запрос моделью по умолчанию.
func (s *Server) rewriteQuery(ctx context.Context, question string) (string, error) {
	return s.rewriteQueryModel(ctx, question, "")
}

// rewriteQueryModel переписывает question в поисковый запрос. model — явная
// модель (пусто → AI_REWRITE_MODEL, иначе основная). Временные сбои (429,
// таймаут, обрыв связи) повторяются — ретраи в chatWithRetry. Лимит токенов
// велик не ради длины ответа: reasoning-модели тратят бюджет на размышления
// (см. quizValidateMaxTokens). Ответ чистится: обрезка, снятие парных
// кавычек; пустой результат — ошибка.
func (s *Server) rewriteQueryModel(ctx context.Context, question, model string) (string, error) {
	if model == "" {
		model = s.cfg.RewriteModel
	}
	if model == "" {
		model = s.cfg.Model
	}
	ans, err := s.chatWithRetry(ctx, model, []api.Message{
		api.SystemMessage(rewriteSystem),
		api.UserMessage(question),
	}, 1024)
	if err != nil {
		return "", fmt.Errorf("модель рерайта: %w", err)
	}
	q := strings.TrimSpace(ans)
	// Модели любят заворачивать ответ в кавычки — снимаем парные.
	if len(q) >= 2 && (q[0] == '"' && q[len(q)-1] == '"' || q[0] == '«' && q[len(q)-1] == '»') {
		q = strings.TrimSpace(q[1 : len(q)-1])
	}
	// Многострочный ответ склеиваем: поиск идёт одной строкой.
	q = strings.Join(strings.Fields(q), " ")
	if q == "" {
		return "", fmt.Errorf("пустой ответ рерайта")
	}
	return q, nil
}
