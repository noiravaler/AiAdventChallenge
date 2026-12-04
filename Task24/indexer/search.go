package indexer

import "sort"

// Hit is one search result: the record plus its score. Score — итоговая
// метрика текущей ступени: cosine (векторный поиск), RRF (гибрид) или
// relevance_score реранкера. Cosine/BM25/ранги ступеней заполняются
// по мере прохождения этапов — панель «Детали» показывает вклад каждой.
type Hit struct {
	Record
	Score float32 `json:"score"`
	// Cosine — близость чанка к вектору запроса (ступень 1, векторный поиск).
	Cosine float32 `json:"cosine,omitempty"`
	// BM25 — лексический score (чем больше, тем лучше; -bm25() из SQLite).
	BM25 float32 `json:"bm25,omitempty"`
	// VecRank / LexRank — позиция чанка в векторной/лексической выдаче (с 1).
	VecRank int `json:"vec_rank,omitempty"`
	LexRank int `json:"lex_rank,omitempty"`
}

// Search scores all records against the normalized query vector and returns
// the top-k hits, most similar first. Записи с другой размерностью (индекс
// строился другой моделью) пропускаются. filter (если не nil) отбирает чанки
// по метаданным — фильтрация по источнику/разделу до сортировки.
func Search(records []Record, query []float32, k int, filter func(Metadata) bool) []Hit {
	if k <= 0 {
		k = 5
	}
	var hits []Hit
	for _, r := range records {
		if len(r.Vector) != len(query) {
			continue // другая размерность/модель — не сравниваем
		}
		if filter != nil && !filter(r.Meta) {
			continue
		}
		score := dot(query, r.Vector)
		hits = append(hits, Hit{Record: r, Score: score, Cosine: score})
	}
	sort.SliceStable(hits, func(i, j int) bool { return hits[i].Score > hits[j].Score })
	if len(hits) > k {
		hits = hits[:k]
	}
	for i := range hits {
		hits[i].VecRank = i + 1
	}
	return hits
}

// dot returns the dot product of two equal-length vectors.
func dot(a, b []float32) float32 {
	var sum float64
	for i := range a {
		sum += float64(a[i]) * float64(b[i])
	}
	return float32(sum)
}
