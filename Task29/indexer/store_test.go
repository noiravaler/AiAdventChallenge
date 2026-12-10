package indexer

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func testRecords(source string, n, dim int) []Record {
	recs := make([]Record, n)
	for i := range recs {
		vec := make([]float32, dim)
		for j := range vec {
			vec[j] = float32(i+1) / float32(j+2)
		}
		recs[i] = Record{
			Chunk: Chunk{
				ID:   chunkID(source, i),
				Text: "текст чанка " + itoaTest(i),
				Meta: Metadata{Source: source, Title: filepath.Base(source), Section: "часть", Ord: i, Strategy: "fixed"},
			},
			Vector: normalizeVector(vec),
		}
	}
	return recs
}

func itoaTest(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [12]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}

// TestSQLiteStore проверяет round-trip, замену источника и статистику.
func TestSQLiteStore(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.db")
	store, err := OpenStore("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	if store.Name() != "sqlite" {
		t.Fatalf("name = %s", store.Name())
	}

	info := SourceInfo{Source: "a.md", Title: "a.md", Strategy: "fixed", Model: "m", Dim: 8, UpdatedAt: "2026-01-01T00:00:00Z"}
	if err := store.SaveSource(info, testRecords("a.md", 5, 8)); err != nil {
		t.Fatalf("SaveSource: %v", err)
	}
	// Второй источник.
	info2 := info
	info2.Source = "b.md"
	if err := store.SaveSource(info2, testRecords("b.md", 3, 8)); err != nil {
		t.Fatal(err)
	}

	all, err := store.All()
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != 8 {
		t.Fatalf("All() = %d records, want 8", len(all))
	}
	// Порядок: по источнику и ord.
	if all[0].Meta.Source != "a.md" || all[0].Meta.Ord != 0 || all[7].Meta.Source != "b.md" {
		t.Fatalf("ordering broken: first=%+v last=%+v", all[0].Meta, all[7].Meta)
	}
	// Вектор пережил BLOB-кодирование.
	if len(all[0].Vector) != 8 {
		t.Fatalf("vector dim = %d, want 8", len(all[0].Vector))
	}

	// Замена источника: 5 чанков → 2, чужие не тронуты.
	if err := store.SaveSource(info, testRecords("a.md", 2, 8)); err != nil {
		t.Fatal(err)
	}
	all, _ = store.All()
	if len(all) != 5 {
		t.Fatalf("after replace: %d records, want 5", len(all))
	}

	// Stats.
	st, err := store.Stats()
	if err != nil {
		t.Fatal(err)
	}
	if st.Store != "sqlite" || st.Chunks != 5 || st.Sources != 2 || st.Dim != 8 || st.Model != "m" {
		t.Fatalf("stats = %+v", st)
	}
	if len(st.List) != 2 {
		t.Fatalf("sources list = %d", len(st.List))
	}

	// Удаление источника.
	if err := store.DeleteSource("a.md"); err != nil {
		t.Fatal(err)
	}
	all, _ = store.All()
	if len(all) != 3 {
		t.Fatalf("after delete: %d records, want 3", len(all))
	}
}

// TestJSONStore — round-trip и формат файла.
func TestJSONStore(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.json")
	store, err := OpenStore("json", path)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	info := SourceInfo{Source: "a.md", Title: "a.md", Strategy: "structure", Model: "m", Dim: 4, UpdatedAt: "t1"}
	if err := store.SaveSource(info, testRecords("a.md", 4, 4)); err != nil {
		t.Fatal(err)
	}
	all, err := store.All()
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != 4 {
		t.Fatalf("All() = %d", len(all))
	}
	if len(all[0].Vector) != 4 {
		t.Fatalf("vector dim = %d", len(all[0].Vector))
	}

	// Замена не дублирует.
	if err := store.SaveSource(info, testRecords("a.md", 1, 4)); err != nil {
		t.Fatal(err)
	}
	all, _ = store.All()
	if len(all) != 1 {
		t.Fatalf("after replace: %d", len(all))
	}

	st, err := store.Stats()
	if err != nil {
		t.Fatal(err)
	}
	if st.Store != "json" || st.Chunks != 1 || st.Sources != 1 || st.Model != "m" {
		t.Fatalf("stats = %+v", st)
	}

	// Файл человекочитаем и содержит метаданные чанка.
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, marker := range []string{`"chunk_id"`, `"meta"`, `"vector"`, `"source"`} {
		if !strings.Contains(string(b), marker) {
			t.Fatalf("json file missing %s: %s", marker, b[:min(200, len(b))])
		}
	}
}

// TestOpenStoreUnknown — неизвестный бэкенд отвергается.
func TestOpenStoreUnknown(t *testing.T) {
	if _, err := OpenStore("faiss", "x.db"); err == nil {
		t.Fatal("expected error for unknown store kind")
	}
	if _, err := OpenStore("sqlite", ""); err == nil {
		t.Fatal("expected error for empty path")
	}
}

// TestSQLiteStoreNoSQLInjection проверяет, что значения метаданных (источник,
// заголовок, раздел) с SQL-символами проходят через хранилище как данные:
// все запросы параметризованы, инъекция невозможна, таблицы не повреждаются.
func TestSQLiteStoreNoSQLInjection(t *testing.T) {
	store, err := OpenStore("sqlite", filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	malicious := []string{
		"a.md'; DROP TABLE chunks;--",
		`b.md"); DELETE FROM sources;--`,
		"c' OR '1'='1.md",
		"d.md`UNION SELECT 1--",
		"e.md\x00nul",
	}
	for i, src := range malicious {
		info := SourceInfo{Source: src, Title: src, Strategy: "fixed", Model: "m", Dim: 4, UpdatedAt: "t"}
		recs := testRecords(src, 1, 4)
		recs[0].Meta.Section = "'; DROP TABLE index_meta;--"
		if err := store.SaveSource(info, recs); err != nil {
			t.Fatalf("SaveSource %d: %v", i, err)
		}
	}

	all, err := store.All()
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != len(malicious) {
		t.Fatalf("records = %d, want %d (данные должны пройти как данные)", len(all), len(malicious))
	}
	seen := map[string]bool{}
	for _, r := range all {
		seen[r.Meta.Source] = true
	}
	for _, src := range malicious {
		if !seen[src] {
			t.Fatalf("источник %q потерялся или изменился", src)
		}
	}
	// Таблицы живы: записи после «инъекций» корректно заменяются и удаляются.
	if err := store.DeleteSource(malicious[0]); err != nil {
		t.Fatalf("DeleteSource: %v", err)
	}
	st, err := store.Stats()
	if err != nil {
		t.Fatal(err)
	}
	if st.Chunks != len(malicious)-1 || st.Sources != len(malicious)-1 {
		t.Fatalf("stats = %d chunks / %d sources, want %d/%d",
			st.Chunks, st.Sources, len(malicious)-1, len(malicious)-1)
	}
}

// TestDirHasTextFiles — детектор непустой папки docs (правила как у
// LoadSource: служебные и скрытые каталоги пропускаются).
func TestDirHasTextFiles(t *testing.T) {
	dir := t.TempDir()
	if DirHasTextFiles(dir) {
		t.Fatal("пустая папка не должна содержать текстовых файлов")
	}
	if DirHasTextFiles(filepath.Join(dir, "нет такой")) {
		t.Fatal("несуществующая папка должна давать false")
	}
	// Файл в .git не считается (служебный каталог).
	git := filepath.Join(dir, ".git")
	if err := os.MkdirAll(git, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(git, "config.md"), []byte("hi"), 0o644); err != nil {
		t.Fatal(err)
	}
	if DirHasTextFiles(dir) {
		t.Fatal("файл внутри .git не должен учитываться")
	}
	// Настоящий документ появился — папка считается непустой.
	if err := os.WriteFile(filepath.Join(dir, "guide.md"), []byte("# Гид\n\nТекст"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !DirHasTextFiles(dir) {
		t.Fatal("guide.md должен быть найден")
	}
}

