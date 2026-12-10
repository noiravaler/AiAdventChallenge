// Окно истории чата по токенам: стратегия «уместиться в контекст»,
// перенесённая из Task12 (бюджеты блоков промпта считаются оценкой
// len/4, старые реплики выбрасываются с головы). История Task28 не
// ограничена — длинный диалог с RAG-контекстом в каждом сообщении
// раздувает промпт; окно отсекает старые реплики, сохраняя системное
// сообщение и текущий вопрос.
package server

import (
	"ai-chat-go/api"
	"ai-chat-go/indexer"
)

// historyWindow обрезает messages до бюджета maxTokens (оценка
// indexer.EstimateTokens, ≤0 — без окна). Правила:
//
//   - текущий вопрос (последнее сообщение) сохраняется всегда, даже если
//     бюджет исчерпан — без него запрос бессмыслен;
//   - системное сообщение (первое в истории) сохраняется всегда: оно
//     задаёт поведение ассистента и стоит ~одного токен-блока;
//   - старые реплики выбрасываются с головы, пока сумма оценок токенов
//     не уложится в бюджет.
//
// Возвращает окно, число выброшенных реплик и оценку токенов окна.
func historyWindow(messages []api.Message, maxTokens int) ([]api.Message, int, int) {
	if len(messages) == 0 {
		return messages, 0, 0
	}
	tokens := make([]int, len(messages))
	total := 0
	for i, m := range messages {
		tokens[i] = indexer.EstimateTokens(m.Content)
		total += tokens[i]
	}
	if maxTokens <= 0 || total <= maxTokens {
		return messages, 0, total
	}
	// С хвоста: последний (вопрос) — всегда, далее пока влезает.
	start := len(messages) - 1
	acc := tokens[start]
	for start > 0 {
		if acc+tokens[start-1] > maxTokens {
			break
		}
		start--
		acc += tokens[start]
	}
	dropped := start
	// Системное сообщение — всегда в промпте (даже вне бюджета).
	if start > 0 && messages[0].Role == "system" {
		start = 0
		acc += tokens[0]
	}
	return messages[start:], dropped, acc
}
