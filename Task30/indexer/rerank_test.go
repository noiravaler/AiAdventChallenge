package indexer

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

// TestRerankParsesScores: сервер возвращает результаты не по порядку —
// клиент раскладывает их по Index, score сохраняется.
func TestRerankParsesScores(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/rerank" {
			http.NotFound(w, r)
			return
		}
		var req rerankRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("bad body: %v", err)
		}
		if req.Query != "код 429" || len(req.Documents) != 3 {
			t.Errorf("unexpected request: %+v", req)
		}
		// Формат GPUStack (Cohere-совместимый): results по индексам.
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model": req.Model,
			"results": []map[string]any{
				{"index": 2, "relevance_score": 0.9},
				{"index": 0, "relevance_score": 0.5},
			},
		})
	}))
	defer srv.Close()

	rr := NewReranker(srv.URL, "key", "test-rerank", 0)
	hits, err := rr.Rerank(context.Background(), "код 429", []string{"a", "b", "c"})
	if err != nil {
		t.Fatalf("Rerank: %v", err)
	}
	if len(hits) != 2 {
		t.Fatalf("ожидали 2 результата, получено %d", len(hits))
	}
	if hits[0].Index != 2 || hits[0].Score < 0.89 || hits[0].Score > 0.91 {
		t.Errorf("hits[0] = %+v", hits[0])
	}
	if hits[1].Index != 0 {
		t.Errorf("hits[1].Index = %d, ждём 0", hits[1].Index)
	}
}

// TestRerankRetriesOn429: 429 (rate limit) повторяется один раз, затем успех.
func TestRerankRetriesOn429(t *testing.T) {
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		if calls == 1 {
			http.Error(w, `{"error":{"message":"Too many requests per minute"}}`, http.StatusTooManyRequests)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"results": []map[string]any{{"index": 0, "relevance_score": 0.42}},
		})
	}))
	defer srv.Close()

	rr := NewReranker(srv.URL, "", "test", 0)
	hits, err := rr.Rerank(context.Background(), "q", []string{"d"})
	if err != nil {
		t.Fatalf("Rerank после ретрая: %v", err)
	}
	if calls != 2 || len(hits) != 1 || hits[0].Score < 0.41 || hits[0].Score > 0.43 {
		t.Errorf("calls=%d hits=%+v", calls, hits)
	}
}

// TestRerankErrorAfterRetry: постоянная ошибка уходит наверх (деградация —
// ответственность caller'а).
func TestRerankErrorAfterRetry(t *testing.T) {
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	defer srv.Close()

	rr := NewReranker(srv.URL, "", "test", 0)
	if _, err := rr.Rerank(context.Background(), "q", []string{"d"}); err == nil {
		t.Fatal("ожидали ошибку после ретрая")
	}
	if calls != 2 {
		t.Errorf("ожидали 2 попытки, было %d", calls)
	}
}

// TestRerankEmptyDocs: пустой список документов — без сетевого вызова.
func TestRerankEmptyDocs(t *testing.T) {
	rr := NewReranker("http://127.0.0.1:1", "", "test", 0) // заведомо недоступен
	hits, err := rr.Rerank(context.Background(), "q", nil)
	if err != nil || hits != nil {
		t.Errorf("ожидали nil/nil, получили %v/%v", hits, err)
	}
}
