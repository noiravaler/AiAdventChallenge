package indexer

import "sort"

// Hit is one search result: the record plus its cosine similarity score
// (вектора нормализованы, поэтому score = скалярное произведение, 1.0 —
// идентичный текст, 0.0 — ортогональный).
type Hit struct {
	Record
	Score float32 `json:"score"`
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
		hits = append(hits, Hit{Record: r, Score: dot(query, r.Vector)})
	}
	sort.SliceStable(hits, func(i, j int) bool { return hits[i].Score > hits[j].Score })
	if len(hits) > k {
		hits = hits[:k]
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
