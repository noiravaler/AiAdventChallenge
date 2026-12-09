package server

// Тесты Task23: двухступенчатый поиск (гибрид → реранкер с порогом и
// топ-K до/после) и переформулировка запроса. Индекс — SQLite в tempdir
// (чтобы работал FTS5); upstream обслуживает /embeddings, /rerank и
// /chat/completions (рерайт).

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
	"ai-chat-go/indexer"
)

// taskUpstream — OpenAI-совместимый endpoint с /rerank: score каждого
// документа вычисляет handler'ом-колбэком (гибкость под сценарий).
type taskUpstream struct {
	*httptest.Server
	rerankCalls int
	chatCalls   int
}

// newTaskUpstream поднимает upstream: /embeddings возвращает [1,0],
// /chat/completions — переформулировку, /rerank — scores по колбэку
// (withRerank=false — ручки /rerank нет вообще: имитация недоступной
// модели для теста деградации).
func newTaskUpstream(t *testing.T, rewriteAnswer string, rerank func(query string, docs []string) []float32) *taskUpstream {
	t.Helper()
	up := &taskUpstream{}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /embeddings", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Input []string `json:"input"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		data := make([]map[string]any, len(req.Input))
		for i := range req.Input {
			data[i] = map[string]any{"index": i, "embedding": []float32{1, 0}}
		}
		writeJSON(w, map[string]any{"data": data})
	})
	if rerank != nil {
		mux.HandleFunc("POST /rerank", func(w http.ResponseWriter, r *http.Request) {
			up.rerankCalls++
			var req struct {
				Query     string   `json:"query"`
				Documents []string `json:"documents"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			scores := rerank(req.Query, req.Documents)
			results := make([]map[string]any, 0, len(scores))
			for i, s := range scores {
				results = append(results, map[string]any{"index": i, "relevance_score": s})
			}
			writeJSON(w, map[string]any{"model": "test-rerank", "results": results})
		})
	}
	mux.HandleFunc("POST /chat/completions", func(w http.ResponseWriter, _ *http.Request) {
		up.chatCalls++
		writeJSON(w, map[string]any{
			"choices": []map[string]any{{
				"message": map[string]any{"role": "assistant", "content": rewriteAnswer},
			}},
		})
	})
	up.Server = httptest.NewServer(mux)
	t.Cleanup(up.Close)
	return up
}

// newTaskServer — веб-чат с SQLite-индексом в tempdir и включённым
// реранкером/рерайтом. Документы подобраны под сценарий «вектор
// промахивается»: точное имя функции, код ошибки.
func newTaskServer(t *testing.T, up *taskUpstream, rerank bool, minScore float64) *httptest.Server {
	t.Helper()
	dir := t.TempDir()
	db := filepath.Join(dir, "index.db")
	store, err := indexer.OpenStore("sqlite", db)
	if err != nil {
		t.Fatal(err)
	}
	recs := []indexer.Record{
		{
			Chunk: indexer.Chunk{
				ID: "docs/api.md#0", Text: "Функция ShouldRetry решает, перезапускать ли упавший тест.",
				Meta: indexer.Metadata{Source: "docs/api.md", Title: "api.md", Section: "Ретраи", Strategy: "structure"},
			},
			Vector: []float32{0.1, 0.99},
		},
		{
			Chunk: indexer.Chunk{
				ID: "docs/api.md#1", Text: "Код 429 значит превышение лимита запросов (rate limit).",
				Meta: indexer.Metadata{Source: "docs/api.md", Title: "api.md", Section: "Лимиты", Strategy: "structure"},
			},
			Vector: []float32{0.2, 0.98},
		},
		{
			Chunk: indexer.Chunk{
				ID: "docs/guide.md#0", Text: "Пирамида тестирования распределяет тесты по уровням: unit, интеграционные, E2E.",
				Meta: indexer.Metadata{Source: "docs/guide.md", Title: "guide.md", Section: "Пирамида", Strategy: "structure"},
			},
			Vector: []float32{0.9, 0.1},
		},
	}
	err = store.SaveSource(indexer.SourceInfo{
		Source: "docs/api.md", Title: "api.md", Strategy: "structure", Model: "test-embed", Dim: 2,
	}, recs[:2])
	if err != nil {
		t.Fatal(err)
	}
	err = store.SaveSource(indexer.SourceInfo{
		Source: "docs/guide.md", Title: "guide.md", Strategy: "structure", Model: "test-embed", Dim: 2,
	}, recs[2:])
	if err != nil {
		t.Fatal(err)
	}
	store.Close()

	client := api.New(up.URL, "test-key", 5*time.Second)
	cfg := config.Config{
		APIKey:         "test-key",
		BaseURL:        up.URL,
		Model:          "test-model",
		Timeout:        5 * time.Second,
		EmbedModel:     "test-embed",
		IndexStore:     "sqlite",
		IndexDB:        db,
		IndexTopK:      3,
		RagTopK:        3,
		RagMaxChars:    4000,
		Rerank:         rerank,
		RerankModel:    "test-rerank",
		RerankMinScore: minScore,
		RagTopKBefore:  10,
		RagTopKAfter:   2,
		Rewrite:        true,
	}
	srv := httptest.NewServer(New(client, cfg).Handler())
	t.Cleanup(srv.Close)
	return srv
}

// Пост-помощник: POST JSON и декодирование ответа в out.
func postJSON(t *testing.T, url, body string, out any) {
	t.Helper()
	resp, err := http.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST %s: %d", url, resp.StatusCode)
	}
	if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
		t.Fatal(err)
	}
}

// Двухступенчатый поиск: реранкер получает кандидатов первой ступени,
// порог отсекает нерелевантные, топ-K после ограничивает выдачу.
func TestSearchRerankTwoStages(t *testing.T) {
	up := newTaskUpstream(t, "", func(query string, docs []string) []float32 {
		// Реранкер «знает» релевантность: ShouldRetry-док — высокий score,
		// пирамида — ниже порога, код 429 — средний.
		scores := make([]float32, len(docs))
		for i, d := range docs {
			switch {
			case strings.Contains(d, "ShouldRetry"):
				scores[i] = 0.9
			case strings.Contains(d, "429"):
				scores[i] = 0.4 // ниже порога 0.5 — отсекается
			default:
				scores[i] = 0.1
			}
		}
		return scores
	})
	ts := newTaskServer(t, up, true, 0.5)

	var out struct {
		Query  string           `json:"query"`
		Rerank map[string]any   `json:"rerank"`
		Stage1 []map[string]any `json:"stage1"`
		Hits   []struct {
			ID    string  `json:"chunk_id"`
			Score float32 `json:"score"`
		} `json:"hits"`
	}
	postJSON(t, ts.URL+"/api/search", `{"query":"что делает ShouldRetry","k":2}`, &out)

	if out.Query != "что делает ShouldRetry" {
		t.Errorf("query = %q", out.Query)
	}
	if up.rerankCalls != 1 {
		t.Fatalf("rerank вызван %d раз, ждём 1", up.rerankCalls)
	}
	after, _ := out.Rerank["after"].(float64)
	if int(after) != 1 {
		t.Errorf("после порога %v хитов, ждём 1 (0.1 отсечён порогом 0.5)", out.Rerank["after"])
	}
	filtered, _ := out.Rerank["filtered"].(float64)
	if int(filtered) != 2 {
		t.Errorf("порог отсёк %v, ждём 2", out.Rerank["filtered"])
	}
	if len(out.Hits) != 1 || out.Hits[0].ID != "docs/api.md#0" {
		t.Errorf("итоговая выдача %+v, ждём только docs/api.md#0", out.Hits)
	}
	if out.Hits[0].Score < 0.89 || out.Hits[0].Score > 0.91 {
		t.Errorf("score итога = %v, ждём 0.9 (relevance_score)", out.Hits[0].Score)
	}
}

// Реранкер недоступен: поиск деградирует к порядку первой ступени, ответ
// остаётся успешным, в info — ошибка.
func TestSearchRerankDegrades(t *testing.T) {
	// Upstream без /rerank — клиент после ретрая вернёт ошибку.
	up := newTaskUpstream(t, "", nil)
	ts := newTaskServer(t, up, true, 0.5)

	var out struct {
		Rerank map[string]any `json:"rerank"`
		Hits   []struct {
			ID string `json:"chunk_id"`
		} `json:"hits"`
	}
	postJSON(t, ts.URL+"/api/search", `{"query":"что делает ShouldRetry","k":2}`, &out)
	if e, _ := out.Rerank["error"].(string); e == "" {
		t.Fatalf("ожидали ошибку реранкера в info, получили %+v", out.Rerank)
	}
	if len(out.Hits) == 0 {
		t.Fatal("деградация должна вернуть хиты первой ступени")
	}
}

// Переформулировка: вопрос переписывается моделью, поиск идёт по
// переформулированному запросу (виден в ответе), ответ на исходный вопрос —
// отдельно (compare).
func TestSearchRewrite(t *testing.T) {
	up := newTaskUpstream(t, "ShouldRetry политика ретраев", func(string, []string) []float32 {
		return nil // реранкер выключен — вызовов не будет
	})
	ts := newTaskServer(t, up, false, 0)

	var out struct {
		Query     string         `json:"query"`
		Rewritten bool           `json:"rewritten"`
		Rewrite   map[string]any `json:"rewrite"`
		Hits      []struct {
			ID string `json:"chunk_id"`
		} `json:"hits"`
	}
	postJSON(t, ts.URL+"/api/search", `{"query":"как понять, перезапускать ли упавший тест","k":3,"rewrite":true}`, &out)
	if !out.Rewritten {
		t.Fatal("рерайт не применился")
	}
	if out.Query != "ShouldRetry политика ретраев" {
		t.Errorf("поисковый запрос = %q, ждём переформулировку", out.Query)
	}
	if up.chatCalls != 1 {
		t.Errorf("рерайт должен быть одним LLM-вызовом, было %d", up.chatCalls)
	}
	if len(out.Hits) == 0 || out.Hits[0].ID != "docs/api.md#0" {
		t.Errorf("по переформулировке ждём docs/api.md#0 первым, получили %+v", out.Hits)
	}
}

// Compare: два прогона в одном ответе — по исходному вопросу и по
// переформулированному; переформулировка попадает только в правую колонку.
func TestSearchCompare(t *testing.T) {
	up := newTaskUpstream(t, "код 429 лимит запросов", func(string, []string) []float32 {
		return nil
	})
	ts := newTaskServer(t, up, false, 0)

	var out struct {
		Question string `json:"question"`
		Original struct {
			Query string `json:"query"`
		} `json:"original"`
		Rewritten struct {
			Query     string `json:"query"`
			Rewritten bool   `json:"rewritten"`
		} `json:"rewritten"`
	}
	postJSON(t, ts.URL+"/api/search/compare",
		`{"query":"что делать, если сервер отвечает слишком часто отказами"}`, &out)
	if out.Question != "что делать, если сервер отвечает слишком часто отказами" {
		t.Errorf("question = %q", out.Question)
	}
	if out.Original.Query != out.Question {
		t.Errorf("оригинальный запрос искажён: %q", out.Original.Query)
	}
	if !out.Rewritten.Rewritten || out.Rewritten.Query != "код 429 лимит запросов" {
		t.Errorf("rewritten = %+v", out.Rewritten)
	}
}

// RAG-чат со включённым реранкером: «Детали» показывают ступени
// (rewrite, stage1, rerank) и итоговые хиты с rank-бейджами.
func TestRAGDetailsShowStages(t *testing.T) {
	up := newTaskUpstream(t, "ShouldRetry", func(_ string, docs []string) []float32 {
		scores := make([]float32, len(docs))
		for i, d := range docs {
			if strings.Contains(d, "ShouldRetry") {
				scores[i] = 0.95
			} else {
				scores[i] = 0.2
			}
		}
		return scores
	})
	ts := newTaskServer(t, up, true, 0.5)

	resp, err := http.Post(ts.URL+"/api/chat", "application/json",
		strings.NewReader(`{"message":"что делает ShouldRetry","rag":true}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat status = %d", resp.StatusCode)
	}

	var dbg map[string]any
	if err := json.NewDecoder(mustGet(t, ts.URL+"/api/debug")).Decode(&dbg); err != nil {
		t.Fatal(err)
	}
	rag, _ := dbg["rag"].(map[string]any)
	if rag == nil {
		t.Fatal("debug must contain rag info")
	}
	if _, ok := rag["stage1"]; !ok {
		t.Error("нет ступени 1 в rag info")
	}
	rr, _ := rag["rerank"].(map[string]any)
	if rr == nil || rr["model"] != "test-rerank" {
		t.Errorf("rerank info = %+v", rr)
	}
	hits, _ := rag["hits"].([]any)
	if len(hits) != 1 {
		t.Errorf("итоговых хитов %d, ждём 1 после порога", len(hits))
	}
}

// Compile-time: context используется хелперами.
var _ = context.Background
