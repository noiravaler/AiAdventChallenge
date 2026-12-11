// Сборка промпта для RAG-ответов: найденные чанки объединяются с вопросом
// пользователя в один текст, который уходит модели вместо «голого» вопроса.
// Дополненная копия живёт только в текущем запросе — история чата хранит
// чистый вопрос (см. server.handleChat). Ответ модели по этому промпту —
// структурированный: ответ → список источников (source · section ·
// chunk_id) → цитаты из найденных чанков. Если релевантных чанков нет
// (релевантность ниже порога), вместо контекста уходит принудительная
// инструкция «не знаю» (NoAnswerPrompt).
package indexer

import (
	"fmt"
	"strings"
)

// AugmentInstruction — инструкция модели, добавляемая перед контекстом:
// отвечать строго по документам, честно признавать отсутствие ответа
// («не знаю», если ответ нельзя однозначно вывести из контекста),
// подкреплять каждый факт ссылкой [N] и перечислять использованные чанки
// в разделе «Источники». Выбран по итогам факторного эксперимента
// над шаблонами промпта (Task28-29): строгий шаблон дал лучшую точность
// на контрольных вопросах.
const AugmentInstruction = "Отвечай строго по приведённому ниже контексту из базы знаний. Правила: 1) Если в контексте нет ни одного факта по теме вопроса или ответ нельзя однозначно вывести из контекста — начни ответ со слов «Не знаю», укажи, какой информации не хватает, и не добавляй ничего от себя. 2) Каждый факт в ответе подкрепляй ссылкой [N] на чанк; утверждений без ссылки не делай. 3) Сохраняй формулировки и цифры контекста дословно: не обобщай, не интерпретируй и не восполняй пробелы своими знаниями. 4) Если факты по теме есть, но вопрос освещён не полностью — перечисли имеющиеся факты и в конце отдельной строкой отметь, чего в контексте нет. 5) В конце ответа отдельной строкой «Источники» перечисли использованные чанки в формате «[N] source · section · chunk_id»."

// NoAnswerInstruction — принудительная инструкция «не знаю»: уходит модели
// вместо контекста, когда релевантных чанков не нашлось (пустой результат
// поиска или всё отсечено порогом релевантности).
const NoAnswerInstruction = "В базе знаний не найдено релевантных фрагментов для этого вопроса (релевантность ниже порога). Ты обязан ответить «не знаю»: начни ответ со слов «Не знаю», кратко объясни, что в базе знаний нет информации по этой теме, и попроси пользователя уточнить или переформулировать вопрос. Не отвечай по памяти и не выдумывай."

// NoAnswerPrompt собирает сообщение для модели, когда релевантность ниже
// порога: инструкция «не знаю» + исходный вопрос (он нужен модели, чтобы
// попросить уточнение по существу).
func NoAnswerPrompt(question string) string {
	var sb strings.Builder
	sb.WriteString(NoAnswerInstruction)
	sb.WriteString("\n\nВопрос: ")
	sb.WriteString(strings.TrimSpace(question))
	return sb.String()
}

// AugmentedQuestion объединяет вопрос с контекстом найденных чанков:
// инструкция → нумерованные чанки (источник · раздел · chunk_id · текст) →
// вопрос. hits пуст — вопрос возвращается без изменений (обычный чат).
// maxChars — бюджет контекста в символах; распределяется в два прохода:
// сначала каждому чанку равная доля, затем неиспользованный остаток
// коротких чанков передаётся длинным, пока бюджет не исчерпан — так
// длинный чанк (код, таблица) не обрезается, пока бюджет свободен.
// Обрезанному чанку, доставшемуся меньше minChunkRunes, бюджет не
// отдаётся вовсе — он выбрасывается (см. distributeBudget). На заголовки
// источников бюджет не расходуется.
func AugmentedQuestion(question string, hits []Hit, maxChars int) string {
	augmented, _ := AugmentedQuestionStats(question, hits, maxChars)
	return augmented
}

// AugmentedQuestionStats — то же, что AugmentedQuestion, плюс сводка
// сборки контекста (ContextStats): сколько чанков вошло/выброшено/обрезано,
// объём в символах и оценка в токенах (EstimateTokens) — для панели
// «Детали» и замеров «сколько потерялось из-за урезанного контекста».
func AugmentedQuestionStats(question string, hits []Hit, maxChars int) (string, ContextStats) {
	if len(hits) == 0 {
		return question, ContextStats{Fit: true}
	}
	if maxChars <= 0 {
		maxChars = 4000
	}
	keep, clip, stats := distributeBudget(hits, maxChars)
	stats.Chunks = len(keep)
	instruction := AugmentInstruction
	var sb strings.Builder
	sb.WriteString(instruction)
	sb.WriteString("\n\nКонтекст:\n")
	contextChars := 0
	contextBytes := 0
	for i, h := range keep {
		section := h.Meta.Section
		if section == "" {
			section = "—"
		}
		text := clipText(h.Text, clip[i])
		runes := len([]rune(text))
		contextChars += runes
		if clip[i] < runes {
			stats.Clipped++
		}
		fmt.Fprintf(&sb, "[%d] %s · %s · id %s\n%s\n",
			i+1, h.Meta.Source, section, h.ID, text)
	}
	stats.ContextChars = contextChars
	// Оценка токенов по байтам собранного блока контекста (инструкция и
	// вопрос в неё не входят — у них фиксированная/незначительная доля).
	contextBytes = sb.Len() - len(instruction) - len("\n\nКонтекст:\n")
	if contextBytes < 0 {
		contextBytes = 0
	}
	stats.ContextTokens = ContextTokens(contextBytes)
	stats.Fit = stats.Dropped == 0 && stats.Clipped == 0
	sb.WriteString("\nВопрос: ")
	sb.WriteString(strings.TrimSpace(question))
	return sb.String(), stats
}
