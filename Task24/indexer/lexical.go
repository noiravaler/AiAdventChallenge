// Лексический поиск рядом с векторным: полнотекстовый поиск SQLite (FTS5,
// BM25-ранжирование) по точному совпадению слов. Вектор хорошо ловит смысл
// («как работать с нестабильными тестами»), но промахивается на точных
// токенах — именах функций (ShouldRetry), кодах ошибок (429), версиях и
// идентификаторах (cobalt-ci-01). Гибрид объединяет обе выдачи через
// Reciprocal Rank Fusion — шкалы cosine и BM25 несопоставимы, зато ранги
// сравнимы всегда.
package indexer

import (
	"sort"
	"strings"
	"unicode"
)

// rrfK — константа Reciprocal Rank Fusion: score(d) = Σ 1/(rrfK + rank).
// 60 — стандартное значение из статьи Cormack et al. (2009).
const rrfK = 60

// LexStore is an optional capability of the index backend: полнотекстовый
// поиск по точным словам. SQLite-хранилище реализует его через FTS5;
// JSON-хранилище — нет, гибрид для него деградирует к векторному поиску.
type LexStore interface {
	// LexSearch возвращает top-k чанков по точному совпадению токенов
	// запроса, отсортированных по BM25 (лучшие раньше).
	LexSearch(query string, k int, filter func(Metadata) bool) ([]Hit, error)
}

// AsLexStore возвращает лексическую способность хранилища или nil.
func AsLexStore(s IndexStore) LexStore {
	lex, _ := s.(LexStore)
	return lex
}

// LexTokens разбивает запрос на токены для FTS5 MATCH: буквы и цифры
// в нижнем регистре. Каждый токен квотируется — служебные символы FTS
// (AND/OR/скобки) не интерпретируются. Возвращает nil для пустого запроса.
func LexTokens(query string) []string {
	fields := strings.FieldsFunc(query, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
	seen := map[string]bool{}
	out := make([]string, 0, len(fields))
	for _, f := range fields {
		f = strings.ToLower(f)
		if len([]rune(f)) < 2 || seen[f] {
			continue
		}
		seen[f] = true
		out = append(out, f)
	}
	return out
}

// LexQuery собирает строку FTS5 MATCH: "tok1" OR "tok2" OR …
// OR-семантика: чанк, где встретился хотя бы один токен, остаётся кандидатом,
// а BM25 поднимает чанки с большим числом совпадений.
func LexQuery(query string) string {
	toks := LexTokens(query)
	if len(toks) == 0 {
		return ""
	}
	quoted := make([]string, len(toks))
	for i, t := range toks {
		quoted[i] = `"` + strings.ReplaceAll(t, `"`, `""`) + `"`
	}
	return strings.Join(quoted, " OR ")
}

// MergeHybrid объединяет векторную и лексическую выдачи в один список через
// RRF: итоговый score каждого чанка — сумма 1/(60+rank) по ступеням, где он
// встретился. Чанк из обеих выдач поднимается над чанком из одной. Ранги
// ступеней сохраняются в Hit (VecRank/LexRank), Cosine и BM25 — тоже.
// Порядок входных списков предполагается отсортированным по убыванию score.
func MergeHybrid(vecHits, lexHits []Hit, k int) []Hit {
	if k <= 0 {
		k = 5
	}
	byID := map[string]*Hit{}
	var order []string
	for rank, h := range vecHits {
		h := h
		h.Score = 1.0 / float32(rrfK+rank+1)
		h.VecRank = rank + 1
		byID[h.ID] = &h
		order = append(order, h.ID)
	}
	for rank, h := range lexHits {
		h := h
		if existing, ok := byID[h.ID]; ok {
			existing.Score += 1.0 / float32(rrfK+rank+1)
			existing.LexRank = rank + 1
			if existing.BM25 == 0 && h.BM25 != 0 {
				existing.BM25 = h.BM25
			}
			continue
		}
		h.Score = 1.0 / float32(rrfK+rank+1)
		h.LexRank = rank + 1
		byID[h.ID] = &h
		order = append(order, h.ID)
	}
	out := make([]Hit, 0, len(order))
	for _, id := range order {
		out = append(out, *byID[id])
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return out[i].ID < out[j].ID // стабильность при равном RRF
	})
	if len(out) > k {
		out = out[:k]
	}
	return out
}
