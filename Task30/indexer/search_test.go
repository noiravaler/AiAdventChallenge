package indexer

import "testing"

func TestSearchTopKAndFilter(t *testing.T) {
	query := []float32{1, 0, 0, 0}
	recs := []Record{
		{Chunk: Chunk{ID: "a#0", Meta: Metadata{Source: "a.md", Section: "x"}}, Vector: []float32{1, 0, 0, 0}},   // 1.0
		{Chunk: Chunk{ID: "a#1", Meta: Metadata{Source: "a.md", Section: "y"}}, Vector: []float32{0.6, 0.8, 0, 0}}, // 0.6
		{Chunk: Chunk{ID: "b#0", Meta: Metadata{Source: "b.md", Section: "x"}}, Vector: []float32{0, 0, 1, 0}},   // 0.0
		{Chunk: Chunk{ID: "c#0", Meta: Metadata{Source: "c.md", Section: "z"}}, Vector: []float32{-1, 0, 0, 0}},  // -1.0
	}

	hits := Search(recs, query, 2, nil)
	if len(hits) != 2 {
		t.Fatalf("top-2 = %d hits", len(hits))
	}
	if hits[0].ID != "a#0" || hits[1].ID != "a#1" {
		t.Fatalf("order broken: %s, %s", hits[0].ID, hits[1].ID)
	}
	if hits[0].Score < 0.9999 || hits[1].Score < 0.59 || hits[1].Score > 0.61 {
		t.Fatalf("scores wrong: %f, %f", hits[0].Score, hits[1].Score)
	}

	// Фильтр по источнику до сортировки.
	hits = Search(recs, query, 5, func(m Metadata) bool { return m.Source == "b.md" })
	if len(hits) != 1 || hits[0].ID != "b#0" {
		t.Fatalf("filter failed: %+v", hits)
	}

	// k больше числа записей — просто все подходящие.
	hits = Search(recs, query, 100, nil)
	if len(hits) != 4 {
		t.Fatalf("k overflow: %d hits", len(hits))
	}
}

func TestSearchSkipsDimMismatch(t *testing.T) {
	query := []float32{1, 0}
	recs := []Record{
		{Chunk: Chunk{ID: "ok#0"}, Vector: []float32{1, 0}},
		{Chunk: Chunk{ID: "other-model#0"}, Vector: []float32{1, 0, 0, 0}}, // другая размерность
	}
	hits := Search(recs, query, 5, nil)
	if len(hits) != 1 || hits[0].ID != "ok#0" {
		t.Fatalf("dim mismatch not skipped: %+v", hits)
	}
}

func TestNormalizeVector(t *testing.T) {
	v := normalizeVector([]float32{3, 4})
	if v[0] < 0.5999 || v[0] > 0.6001 || v[1] < 0.7999 || v[1] > 0.8001 {
		t.Fatalf("normalized wrong: %v", v)
	}
	// Нулевой вектор не взрывается.
	z := normalizeVector([]float32{0, 0})
	if z[0] != 0 || z[1] != 0 {
		t.Fatalf("zero vector changed: %v", z)
	}
}
