// Сборка промпта для RAG-ответов: найденные чанки объединяются с вопросом
// пользователя в один текст, который уходит модели вместо «голого» вопроса.
// Дополненная копия живёт только в текущем запросе — история чата хранит
// чистый вопрос (см. server.handleChat).
package indexer

import (
	"fmt"
	"strings"
)

// AugmentInstruction — инструкция модели, добавляемая перед контекстом:
// отвечать по документам, честно признавать отсутствие ответа, ссылаться
// на источники.
const AugmentInstruction = "Используй приведённый ниже контекст из базы знаний для ответа на вопрос. Опирайся только на него: если ответа в контексте нет — скажи об этом прямо, не выдумывай. Ссылайся на источники в формате [N]."

// AugmentedQuestion объединяет вопрос с контекстом найденных чанков:
// инструкция → нумерованные чанки (источник · раздел · текст) → вопрос.
// hits пуст — вопрос возвращается без изменений (обычный чат). maxChars —
// бюджет контекста в символах: он делится поровну между чанками, каждый
// текст дополнительно обрезается до своей доли, чтобы уместить больше
// источников; на заголовки источников бюджет не расходуется.
func AugmentedQuestion(question string, hits []Hit, maxChars int) string {
	if len(hits) == 0 {
		return question
	}
	if maxChars <= 0 {
		maxChars = 4000
	}
	per := maxChars / len(hits)
	if per < 1 {
		per = 1
	}
	var sb strings.Builder
	sb.WriteString(AugmentInstruction)
	sb.WriteString("\n\nКонтекст:\n")
	for i, h := range hits {
		section := h.Meta.Section
		if section == "" {
			section = "—"
		}
		fmt.Fprintf(&sb, "[%d] %s · %s\n%s\n",
			i+1, h.Meta.Source, section, clipText(h.Text, per))
	}
	sb.WriteString("\nВопрос: ")
	sb.WriteString(strings.TrimSpace(question))
	return sb.String()
}
