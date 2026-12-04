package indexer

import (
	"context"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// fakeEmbeddingsHandler отвечает на /embeddings детерминированным вектором:
// первая компонента — хеш текста, остальное — константа. Позволяет проверять
// поиск: похожие тексты получают похожие вектора.
func fakeEmbeddingsHandler(t *testing.T, calls *int, wantModel string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/embeddings" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		body, _ := io.ReadAll(r.Body)
		if wantModel != "" {
			var req embeddingRequest
			if err := json.Unmarshal(body, &req); err != nil {
				t.Errorf("decode request: %v", err)
				http.Error(w, "bad", 400)
				return
			}
			if req.Model != wantModel {
				t.Errorf("model = %q, want %q", req.Model, wantModel)
			}
		}
		if calls != nil {
			*calls++
		}
		var req struct {
			Input []string `json:"input"`
		}
		_ = json.Unmarshal(body, &req)
		type item struct {
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		}
		resp := struct {
			Data []item `json:"data"`
		}{}
		for i, text := range req.Input {
			v := make([]float32, 4)
			v[0] = float32(len(text)%10) + 1 // «похожесть» по длине
			v[1] = 1
			v[2] = 0.5
			if strings.Contains(text, "планировщик") {
				v[3] = 1 // маркер темы
			}
			resp.Data = append(resp.Data, item{Index: i, Embedding: v})
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	})
}

func TestEmbedderBatchingAndNormalization(t *testing.T) {
	var calls int
	srv := httptest.NewServer(fakeEmbeddingsHandler(t, &calls, "test-embed"))
	defer srv.Close()

	e := NewEmbedder(srv.URL, "key", "test-embed", 5*time.Second)
	texts := make([]string, 70) // 70 текстов → 3 батча по умолчанию (32)
	for i := range texts {
		texts[i] = "текст для эмбеддинга"
	}
	vecs, err := e.Embed(context.Background(), texts)
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if len(vecs) != 70 {
		t.Fatalf("got %d vectors, want 70", len(vecs))
	}
	if calls < 3 {
		t.Fatalf("expected >=3 batched calls, got %d", calls)
	}
	for i, v := range vecs {
		if len(v) != 4 {
			t.Fatalf("vector %d dim = %d", i, len(v))
		}
		var sum float64
		for _, x := range v {
			sum += float64(x) * float64(x)
		}
		if math.Abs(sum-1) > 1e-4 {
			t.Fatalf("vector %d not normalized: sum=%f", i, sum)
		}
	}
}

func TestEmbedderAPIError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":{"message":"bad key","type":"auth"}}`))
	}))
	defer srv.Close()

	e := NewEmbedder(srv.URL, "wrong", "m", 5*time.Second)
	if _, err := e.EmbedOne(context.Background(), "текст"); err == nil {
		t.Fatal("expected error for 401")
	} else if !strings.Contains(err.Error(), "bad key") {
		t.Fatalf("error should carry API message, got: %v", err)
	}
}

func TestPipelineBuildAndQuery(t *testing.T) {
	dir := t.TempDir()
	files := map[string]string{
		"docs/plan.md": "# План\n\n## Планировщик\n\nПланировщик запускает задачи по расписанию и хранит их в SQLite.\n\n## Поиск\n\nПоиск сравнивает вектора запроса и чанков.\n",
		"docs/faq.txt": "Вопрос про эмбеддинги.\n\nОтвет: эмбеддинги считаются на сервере.\n",
	}
	for name, content := range files {
		if err := writeTestFile(dir+"/"+name, content); err != nil {
			t.Fatal(err)
		}
	}

	srv := httptest.NewServer(fakeEmbeddingsHandler(t, nil, ""))
	defer srv.Close()
	e := NewEmbedder(srv.URL, "", "test-embed", 5*time.Second)

	dbPath := dir + "/index.db"
	store, err := OpenStore("sqlite", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	var logs []string
	p := NewPipeline(e, store, Options{Strategy: "structure", MaxSize: 500})
	p.Logf = func(f string, a ...any) { logs = append(logs, f) }

	res, err := p.Build(context.Background(), dir+"/docs")
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if res.Sources != 2 || res.Chunks < 3 {
		t.Fatalf("build result: sources=%d chunks=%d", res.Sources, res.Chunks)
	}
	if len(logs) == 0 {
		t.Fatal("expected progress logs")
	}

	// Повторная сборка того же источника не должна дублировать чанки.
	if _, err := p.Build(context.Background(), dir+"/docs/faq.txt"); err != nil {
		t.Fatalf("rebuild: %v", err)
	}
	st, err := store.Stats()
	if err != nil {
		t.Fatal(err)
	}
	if st.Chunks != res.Chunks { // plan.md остался, faq.txt перезаписан
		t.Fatalf("chunks after rebuild = %d, want %d (дубликаты?)", st.Chunks, res.Chunks)
	}
	if st.Sources != 2 {
		t.Fatalf("sources = %d, want 2", st.Sources)
	}

	// Поиск: запрос про планировщик должен вернуть соответствующий чанк.
	hits, err := p.Query(context.Background(), "расскажи про планировщик задач", 2, nil)
	if err != nil {
		t.Fatalf("Query: %v", err)
	}
	if len(hits) == 0 {
		t.Fatal("no hits")
	}
	if !strings.Contains(hits[0].Text, "Планировщик") {
		t.Fatalf("top hit = %q, want чанк про планировщик", hits[0].Text)
	}
	if hits[0].Meta.Source == "" || hits[0].Meta.Section == "" || hits[0].ID == "" {
		t.Fatalf("metadata incomplete: %+v", hits[0].Meta)
	}

	// Фильтр по источнику.
	faqHits, err := p.Query(context.Background(), "планировщик", 5, func(m Metadata) bool { return m.Source == dir+"/docs/faq.txt" })
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range faqHits {
		if h.Meta.Source != dir+"/docs/faq.txt" {
			t.Fatalf("filter leaked: %s", h.Meta.Source)
		}
	}

	// Формат для модели: источник и раздел присутствуют в тексте.
	formatted := FormatHits(hits, 100)
	if !strings.Contains(formatted, "score") || !strings.Contains(formatted, "Планировщик") {
		t.Fatalf("FormatHits output unexpected: %q", formatted)
	}
}

func TestPipelineQueryEmptyIndex(t *testing.T) {
	srv := httptest.NewServer(fakeEmbeddingsHandler(t, nil, ""))
	defer srv.Close()
	store, err := OpenStore("json", t.TempDir()+"/idx.json")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	p := NewPipeline(NewEmbedder(srv.URL, "", "m", time.Second), store, Options{Strategy: "fixed", Size: 200})
	hits, err := p.Query(context.Background(), "запрос", 5, nil)
	if err != nil {
		t.Fatalf("Query on empty index: %v", err)
	}
	if len(hits) != 0 {
		t.Fatalf("expected 0 hits, got %d", len(hits))
	}
	if FormatHits(nil, 100) == "" {
		t.Fatal("FormatHits(nil) should explain emptiness")
	}
}

// writeTestFile создаёт файл вместе с каталогами.
func writeTestFile(path, content string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, []byte(content), 0o644)
}
