// Управление контекстом RAG: оценка объёма в токенах и стратегия
// «уместиться в бюджет». Паттерн перенесён из Task11-12 (server/memory.go):
// токенизатора нет, объём считается оценкой len(text)/4 — по байтам.
// Для кириллицы (2 байта/символ) это ~0.5 токена на символ, для латиницы
// ~0.25 — обе оценки близки к реальным BPE-токенизаторам Qwen, а завышение
// безопаснее занижения: бюджет срабатывает раньше, чем контекст реально
// переполнит окно модели.
package indexer

// EstimateTokens — грубая оценка числа токенов строки: (байты+3)/4.
// Тот же приём, что в Task12 (estimateTokens в server/memory.go).
func EstimateTokens(s string) int {
	return (len(s) + 3) / 4
}

// minChunkRunes — минимальная осмысленная доля чанка в контексте (в символах).
// Если по бюджету чанку причитается меньше, он выбрасывается целиком:
// огрызок в 30–50 символов без начала фразы бесполезен модели и лишь
// сдувает бюджет у полных чанков. Лучше меньше чанков, чем все обрезанные.
const minChunkRunes = 200

// ContextStats — сводка сборки контекста (панель «Детали» и раннер
// контрольных вопросов): сколько чанков пришло/вошло, сколько выброшено
// целиком и обрезано, объём в символах и оценка в токенах.
type ContextStats struct {
	Requested     int  `json:"requested"`      // чанков пришло на вход
	Chunks        int  `json:"chunks"`         // чанков вошло в контекст
	Dropped       int  `json:"dropped"`        // выброшено целиком (не хватило минимума)
	Clipped       int  `json:"clipped"`        // обрезано частично
	ContextChars  int  `json:"context_chars"`  // суммарный объём текстов чанков, символов
	ContextTokens int  `json:"context_tokens"` // оценка объёма контекста в токенах
	BudgetChars   int  `json:"budget_chars"`   // бюджет контекста в символах
	Fit           bool `json:"fit"`            // уместился без обрезок и выбросов
}

// ContextTokens вычисляет (байты+3)/4 — та же оценка, что EstimateTokens,
// но для уже подсчитанного объёма в байтах (чтобы не копировать текст).
func ContextTokens(bytes int) int {
	return (bytes + 3) / 4
}

// distributeBudget распределяет бюджет символов maxChars между hits и
// возвращает оставшиеся чанки с их длинами клипа. Два механизма:
//
//  1. Двухпроходное распределение (как раньше): каждому чанку равная доля,
//     затем неиспользованный остаток коротких чанков передаётся длинным.
//  2. Выброс слабейшего чанка: если после распределения обрезанный чанк
//     получил меньше minChunkRunes, он выбрасывается целиком (последний
//     в списке = худший по score — hits приходят отсортированными), бюджет
//     перераспределяется, и всё повторяется. Так вместо «каши» из огрызков
//     остаётся несколько полных чанков.
func distributeBudget(hits []Hit, maxChars int) ([]Hit, []int, ContextStats) {
	stats := ContextStats{Requested: len(hits), BudgetChars: maxChars}
	if len(hits) == 0 {
		return nil, nil, stats
	}
	keep := hits
	var clip []int
	for {
		lens := make([]int, len(keep))
		for i, h := range keep {
			lens[i] = len([]rune(h.Text))
		}
		clip = make([]int, len(keep))
		budget := maxChars
		share := budget / len(keep)
		if share < 1 {
			share = 1
		}
		need := 0 // чанки, которым равная доля не хватило
		for i := range keep {
			take := lens[i]
			if take > share {
				take = share
				need++
			}
			clip[i] = take
			budget -= take
		}
		for need > 0 && budget > 0 {
			add := budget / need
			if add < 1 {
				add = 1
			}
			spent := 0
			for i := range keep {
				if budget == 0 {
					break
				}
				if clip[i] >= lens[i] {
					continue
				}
				take := lens[i] - clip[i]
				if take > add {
					take = add
				}
				if take > budget {
					take = budget
				}
				clip[i] += take
				budget -= take
				spent += take
				if clip[i] == lens[i] {
					need--
				}
			}
			if spent == 0 {
				break
			}
		}
		// Обрезанный чанк, которому досталось меньше минимума, выбрасываем
		// целиком и перераспределяем его бюджет. Последний в списке —
		// худший по score, ищем с конца.
		worst := -1
		for i := len(keep) - 1; i >= 0; i-- {
			if lens[i] > clip[i] && clip[i] < minChunkRunes {
				worst = i
				break
			}
		}
		if worst < 0 || len(keep) == 1 {
			// Один чанк не выбрасываем: неполный контекст лучше пустого.
			return keep, clip, stats
		}
		keep = append(keep[:worst], keep[worst+1:]...)
		stats.Dropped++
	}
}
