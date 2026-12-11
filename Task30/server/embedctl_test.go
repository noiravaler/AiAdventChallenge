package server

// Тесты тумблера «локальная модель эмбеддингов» (server/embedctl.go):
// ВКЛ предзагружает веса (POST /api/embed с keep_alive), ВЫКЛ выгружает
// (keep_alive=0); состояние отдаётся в блоке «embed» ответа
// GET /api/embed-models; reserved-модели (Polza) тумблером не управляются.

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
)

// embedOllamaFake — фейковая native API Ollama: /api/ps отражает, загружена
// ли модель, /api/embed запоминает payload-ы прогрева/выгрузки. keep_alive
// типа string — загрузка, число (0) — выгрузка.
type embedOllamaFake struct {
	mu     sync.Mutex
	loaded bool
	warm   []map[string]any
}

func (f *embedOllamaFake) handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/ps":
			f.mu.Lock()
			models := []any{}
			if f.loaded {
				models = append(models, map[string]any{"name": "test-embed:latest"})
			}
			f.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"models": models})
		case "/api/embed":
			var payload map[string]any
			_ = json.NewDecoder(r.Body).Decode(&payload)
			f.mu.Lock()
			f.warm = append(f.warm, payload)
			_, unload := payload["keep_alive"].(float64) // 0 — выгрузка
			f.loaded = !unload
			f.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"model": payload["model"], "embeddings": []any{}})
		default:
			http.NotFound(w, r)
		}
	})
}

// embedTestServer — сервер с локальным endpoint эмбеддингов (EmbedBaseURL
// указывает на фейковую Ollama) и основной endpoint, никуда не ведущий.
func embedTestServer(t *testing.T, fake *embedOllamaFake) *httptest.Server {
	t.Helper()
	oll := httptest.NewServer(fake.handler())
	t.Cleanup(oll.Close)
	client := api.New("http://unused-upstream", "test-key", 5*time.Second)
	cfg := config.Config{
		APIKey:       "test-key",
		BaseURL:      "http://unused-upstream",
		Model:        "test-model",
		EmbedModel:   "test-embed",
		EmbedBaseURL: oll.URL, // корень native API = EmbedBaseURL без "/v1"
		Timeout:      5 * time.Second,
	}
	ts := httptest.NewServer(New(client, cfg).Handler())
	t.Cleanup(ts.Close)
	return ts
}

func getEmbedStatus(t *testing.T, ts *httptest.Server) embedStatus {
	t.Helper()
	resp, err := http.Get(ts.URL + "/api/embed-models")
	if err != nil {
		t.Fatalf("GET /api/embed-models: %v", err)
	}
	defer resp.Body.Close()
	var d struct {
		Embed embedStatus `json:"embed"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&d); err != nil {
		t.Fatalf("decode: %v", err)
	}
	return d.Embed
}

// TestEmbedModelToggleLifecycle — ВКЛ предзагружает веса с keep_alive,
// ВЫКЛ выгружает (keep_alive=0), статус в блоке «embed» следует за состоянием.
func TestEmbedModelToggleLifecycle(t *testing.T) {
	fake := &embedOllamaFake{}
	ts := embedTestServer(t, fake)

	// Старт: сервер отвечает, модель не в памяти.
	if st := getEmbedStatus(t, ts); !st.Local || !st.Reachable || st.Loaded {
		t.Fatalf("начальный статус: %+v", st)
	}

	// ВКЛ: предзагрузка весов.
	resp, err := http.Post(ts.URL+"/api/embed-models", "application/json", strings.NewReader(`{"enabled":true}`))
	if err != nil {
		t.Fatalf("POST enabled=true: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST enabled=true: HTTP %d", resp.StatusCode)
	}
	var d struct {
		Embed embedStatus `json:"embed"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&d); err != nil {
		t.Fatal(err)
	}
	if !d.Embed.Loaded {
		t.Fatalf("после ВКЛ loaded=false: %+v", d.Embed)
	}
	fake.mu.Lock()
	if len(fake.warm) != 1 {
		t.Fatalf("вызовов /api/embed: %d, хотим 1", len(fake.warm))
	}
	payload := fake.warm[0]
	fake.mu.Unlock()
	if payload["model"] != "test-embed" || payload["keep_alive"] != "30m" {
		t.Fatalf("payload прогрева: %v", payload)
	}
	if _, hasInput := payload["input"]; !hasInput {
		t.Fatalf("в payload прогрева нет input: %v", payload)
	}

	// Повторный ВКЛ идемпотентен: новых вызовов нет.
	resp2, err := http.Post(ts.URL+"/api/embed-models", "application/json", strings.NewReader(`{"enabled":true}`))
	if err != nil {
		t.Fatal(err)
	}
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("повторный ВКЛ: HTTP %d", resp2.StatusCode)
	}
	fake.mu.Lock()
	n := len(fake.warm)
	fake.mu.Unlock()
	if n != 1 {
		t.Fatalf("повторный ВКЛ добавил вызовов /api/embed: %d, хотим 1", n)
	}

	// ВЫКЛ: выгрузка keep_alive=0.
	resp3, err := http.Post(ts.URL+"/api/embed-models", "application/json", strings.NewReader(`{"enabled":false}`))
	if err != nil {
		t.Fatalf("POST enabled=false: %v", err)
	}
	defer resp3.Body.Close()
	if resp3.StatusCode != http.StatusOK {
		t.Fatalf("POST enabled=false: HTTP %d", resp3.StatusCode)
	}
	if err := json.NewDecoder(resp3.Body).Decode(&d); err != nil {
		t.Fatal(err)
	}
	if d.Embed.Loaded {
		t.Fatalf("после ВЫКЛ loaded=true: %+v", d.Embed)
	}
	fake.mu.Lock()
	last := fake.warm[len(fake.warm)-1]
	fake.mu.Unlock()
	if last["keep_alive"] != float64(0) {
		t.Fatalf("payload выгрузки: %v", last)
	}
}

// TestEmbedModelStatusReservedRemote — reserved-модель живёт на внешнем
// провайдере: local=false, тумблер недоступен, ВКЛ отклоняется.
func TestEmbedModelStatusReservedRemote(t *testing.T) {
	fake := &embedOllamaFake{}
	oll := httptest.NewServer(fake.handler())
	defer oll.Close()
	client := api.New("http://unused-upstream", "test-key", 5*time.Second)
	cfg := config.Config{
		APIKey:       "test-key",
		BaseURL:      "http://unused-upstream",
		Model:        "test-model",
		EmbedModel:   "baai/bge-m3", // reserved (Polza)
		EmbedBaseURL: oll.URL,
		PolzaBaseURL: "https://polza.example/v1",
		PolzaAPIKey:  "polza-key",
		Timeout:      5 * time.Second,
	}
	ts := httptest.NewServer(New(client, cfg).Handler())
	defer ts.Close()

	st := getEmbedStatus(t, ts)
	if st.Local {
		t.Fatalf("reserved-модель не должна считаться локальной: %+v", st)
	}
	if st.Model != "baai/bge-m3" {
		t.Fatalf("model = %q", st.Model)
	}

	resp, err := http.Post(ts.URL+"/api/embed-models", "application/json", strings.NewReader(`{"enabled":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadGateway {
		t.Fatalf("ВКЛ для reserved-модели: HTTP %d, хотим 502", resp.StatusCode)
	}
}
