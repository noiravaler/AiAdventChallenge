package indexer

import (
	"context"
	"path/filepath"
	"testing"
)

// lexTestRecords — чанки под сценарии, где вектор промахивается: точное имя
// функции, код ошибки, версия. Вектора подобраны так, чтобы cosine-поиск
// ранжировал «похожие по смыслу» документы выше точных токенов.
func lexTestRecords() []Record {
	return []Record{
		lexRec("docs/code.go#0", "docs/code.go", "Ретраи", "func ShouldRetry проверяет, можно ли перезапустить упавший тест по политике ретраев.", 0.9),
		lexRec("docs/guide.md#0", "docs/guide.md", "Нестабильность", "Нестабильные тесты изолируют в карантин и ищут корневую причину сбоев.", 0.85),
		lexRec("docs/guide.md#1", "docs/guide.md", "Лимиты", "Код 429 означает превышение лимита запросов: ответ вернулся с rate limit.", 0.1),
		lexRec("docs/rel.md#0", "docs/rel.md", "Версии", "Обновление на версию 2.4.1 требует миграции схемы базы.", 0.05),
	}
}

// lexRec — чанк с двухмерным вектором [v, 1-v] для лексических тестов.
func lexRec(id, source, section, text string, v float32) Record {
	return Record{
		Chunk: Chunk{
			ID: id, Text: text,
			Meta: Metadata{Source: source, Title: source, Section: section, Strategy: "structure"},
		},
		Vector: []float32{v, 1 - v},
	}
}

// newLexStore — SQLite-хранилище в tempdir с готовыми чанками.
func newLexStore(t *testing.T, recs []Record) IndexStore {
	t.Helper()
	st, err := openSQLite(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatalf("openSQLite: %v", err)
	}
	t.Cleanup(func() { st.Close() })
	bySource := map[string][]Record{}
	for _, r := range recs {
		bySource[r.Meta.Source] = append(bySource[r.Meta.Source], r)
	}
	for src, rs := range bySource {
		if err := st.SaveSource(SourceInfo{Source: src, Title: src, Strategy: "structure", Model: "t", Dim: 2}, rs); err != nil {
			t.Fatalf("SaveSource %s: %v", src, err)
		}
	}
	return st
}

// TestLexTokens: токенизация с дедупликацией и отбрасыванием однобуквенных.
func TestLexTokens(t *testing.T) {
	cases := []struct {
		in   string
		want []string
	}{
		{"Что делает ShouldRetry?", []string{"что", "делает", "shouldretry"}},
		{"код ошибки 429 (rate limit)", []string{"код", "ошибки", "429", "rate", "limit"}},
		{"cobalt-ci-01 и v2", []string{"cobalt", "ci", "01", "v2"}}, // «и» — 1 буква, отброшена
		{"!!! ???", nil},
		{"a я и он", []string{"он"}}, // однобуквенные отброшены
	}
	for _, c := range cases {
		got := LexTokens(c.in)
		if len(got) != len(c.want) {
			t.Errorf("LexTokens(%q) = %v, ждём %v", c.in, got, c.want)
			continue
		}
		for i := range got {
			if got[i] != c.want[i] {
				t.Errorf("LexTokens(%q)[%d] = %q, ждём %q", c.in, i, got[i], c.want[i])
			}
		}
	}
}

// TestLexQuery: токены длиннее трёх букв идут префиксами (`"делае"*` —
// покрытие словоформ: стемминга у FTS5/unicode61 нет), короткие — точные.
func TestLexQuery(t *testing.T) {
	got := LexQuery("Что делает ShouldRetry?")
	want := `"что" OR "делае"* OR "shoul"*`
	if got != want {
		t.Errorf("LexQuery = %q, ждём %q", got, want)
	}
	if got := LexQuery("ретрай теста"); got != `"ретра"* OR "тест"*` {
		t.Errorf("LexQuery(ретрай теста) = %q, ждём префиксы", got)
	}
	if LexQuery("!?") != "" {
		t.Errorf("пустой запрос должен давать пустой MATCH")
	}
}

// TestLexSearchExactTokens: FTS5 находит точные имена функций, коды ошибок
// и версии — то, на чём промахивается векторный поиск.
func TestLexSearchExactTokens(t *testing.T) {
	st := newLexStore(t, lexTestRecords()).(*sqliteStore)
	cases := []struct {
		query string
		want  string // chunk_id лучшего результата
	}{
		{"что делает ShouldRetry", "docs/code.go#0"},
		{"какой код ошибки при превышении лимита 429", "docs/guide.md#1"},
		{"обновление на версию 2.4.1", "docs/rel.md#0"},
	}
	for _, c := range cases {
		hits, err := st.LexSearch(c.query, 3, nil)
		if err != nil {
			t.Fatalf("LexSearch(%q): %v", c.query, err)
		}
		if len(hits) == 0 {
			t.Errorf("LexSearch(%q): пусто", c.query)
			continue
		}
		if hits[0].ID != c.want {
			t.Errorf("LexSearch(%q): лучший %s, ждём %s", c.query, hits[0].ID, c.want)
		}
		if hits[0].BM25 <= 0 {
			t.Errorf("LexSearch(%q): BM25 = %v, ждём > 0", c.query, hits[0].BM25)
		}
	}
}

// TestLexSearchStems: префиксные запросы связывают словоформы — «ретрай»
// находит чанк со словом «ретраи». Раньше (точный MATCH, unicode61 без
// стемминга) такой чанк получал bm25=0 и выпадал из гибрида.
func TestLexSearchStems(t *testing.T) {
	recs := append(lexTestRecords(), lexRec("docs/faq.txt#0", "docs/faq.txt", "Ретраи",
		"Ретраи — обезболивающее, а не лечение: если тест зелёный со второго раза, он всё ещё красный с точки зрения доверия.", 0.3))
	st := newLexStore(t, recs).(*sqliteStore)
	hits, err := st.LexSearch("ретрай со второго раза", 3, nil)
	if err != nil {
		t.Fatalf("LexSearch: %v", err)
	}
	if len(hits) == 0 {
		t.Fatal("LexSearch: пусто")
	}
	if hits[0].ID != "docs/faq.txt#0" {
		t.Errorf("лучший %s, ждём docs/faq.txt#0", hits[0].ID)
	}
	if hits[0].BM25 <= 0 {
		t.Errorf("BM25 = %v, ждём > 0", hits[0].BM25)
	}
}

// TestLexSearchFilter: фильтр по источнику применяется до k.
func TestLexSearchFilter(t *testing.T) {
	st := newLexStore(t, lexTestRecords()).(*sqliteStore)
	hits, err := st.LexSearch("тест карантин лимит версия", 10, func(m Metadata) bool {
		return m.Source == "docs/guide.md"
	})
	if err != nil {
		t.Fatalf("LexSearch: %v", err)
	}
	for _, h := range hits {
		if h.Meta.Source != "docs/guide.md" {
			t.Errorf("прошёл фильтр чужой источник: %s", h.Meta.Source)
		}
	}
}

// TestBackfillFTS: индекс, построенный до появления FTS5, достраивается
// при открытии без пересборки.
func TestBackfillFTS(t *testing.T) {
	st := newLexStore(t, lexTestRecords()).(*sqliteStore)
	// Ломаем синхронизацию: опустошаем FTS в обход SaveSource.
	if _, err := st.db.Exec(`DELETE FROM chunks_fts`); err != nil {
		t.Fatalf("clear fts: %v", err)
	}
	hits, err := st.LexSearch("ShouldRetry", 3, nil)
	if err != nil {
		t.Fatalf("LexSearch после порчи: %v", err)
	}
	if len(hits) != 0 {
		t.Fatalf("FTS должен был опустеть")
	}
	// Переоткрытие запускает backfillFTS.
	st2, err := openSQLite(st.path)
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	defer st2.Close()
	hits, err = st2.LexSearch("ShouldRetry", 3, nil)
	if err != nil {
		t.Fatalf("LexSearch после backfill: %v", err)
	}
	if len(hits) == 0 || hits[0].ID != "docs/code.go#0" {
		t.Errorf("backfill не восстановил поиск: %+v", hits)
	}
}

// TestQueryHybridMergesLexAndVector: гибрид поднимает чанк, найденный
// обеими ступенями, и добавляет чисто-лексические находки.
func TestQueryHybridMergesLexAndVector(t *testing.T) {
	st := newLexStore(t, lexTestRecords())
	lex := AsLexStore(st)
	if lex == nil {
		t.Fatal("sqlite-хранилище должно реализовывать LexStore")
	}
	// Эмбеддер недоступен — проверяем только лексическую ветку через MergeHybrid.
	vecHits := []Hit{
		{Record: Record{Chunk: Chunk{ID: "docs/guide.md#0", Text: "карантин"}}, Score: 0.9, Cosine: 0.9},
	}
	lexHits, err := lex.LexSearch("код 429", 5, nil)
	if err != nil {
		t.Fatalf("LexSearch: %v", err)
	}
	merged := MergeHybrid(vecHits, lexHits, 5)
	if len(merged) == 0 {
		t.Fatal("гибрид пуст")
	}
	// Чанк из обеих выдач имел бы двойной RRF; здесь векторный уникален,
	// поэтому первый — либо он, либо лучший лексический.
	var hasLex bool
	for _, h := range merged {
		if h.LexRank > 0 {
			hasLex = true
			if h.BM25 <= 0 {
				t.Errorf("лексический хит без BM25: %+v", h.ID)
			}
		}
		if h.VecRank > 0 && h.Cosine != 0.9 {
			t.Errorf("векторный хит потерял cosine: %+v", h)
		}
	}
	if !hasLex {
		t.Errorf("в гибриде нет лексических хитов: %+v", merged)
	}
}

// TestMergeHybridDoubleSource: чанк из обеих выдач получает двойной RRF
// и поднимается наверх.
func TestMergeHybridDoubleSource(t *testing.T) {
	vecHits := []Hit{
		{Record: Record{Chunk: Chunk{ID: "a"}}, Score: 0.9, Cosine: 0.9},
		{Record: Record{Chunk: Chunk{ID: "b"}}, Score: 0.5, Cosine: 0.5},
	}
	lexHits := []Hit{
		{Record: Record{Chunk: Chunk{ID: "b"}}, BM25: 2.0},
		{Record: Record{Chunk: Chunk{ID: "c"}}, BM25: 1.0},
	}
	merged := MergeHybrid(vecHits, lexHits, 5)
	if len(merged) != 3 {
		t.Fatalf("ждём 3 хита, получено %d", len(merged))
	}
	if merged[0].ID != "b" {
		t.Errorf("наверху должен быть 'b' (обе ступени), получили %s", merged[0].ID)
	}
	if merged[0].VecRank != 2 || merged[0].LexRank != 1 {
		t.Errorf("ранги 'b': vec=%d lex=%d, ждём 2/1", merged[0].VecRank, merged[0].LexRank)
	}
	if merged[0].BM25 != 2.0 {
		t.Errorf("'b' потерял BM25: %v", merged[0].BM25)
	}
}

// TestJSONStoreNoLex: JSON-хранилище не реализует LexStore — гибрид
// деградирует к векторному поиску (AsLexStore == nil).
func TestJSONStoreNoLex(t *testing.T) {
	st, err := openJSON(filepath.Join(t.TempDir(), "index.json"))
	if err != nil {
		t.Fatalf("openJSON: %v", err)
	}
	defer st.Close()
	if AsLexStore(st) != nil {
		t.Error("JSON-хранилище не должно реализовывать LexStore")
	}
	_ = context.Background()
}
