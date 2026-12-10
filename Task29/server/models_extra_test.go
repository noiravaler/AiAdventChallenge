package server

// Тесты Task26: merged-список моделей (локальная Ollama + GPUStack как
// extra-провайдер) и маршрутизация запроса на правильный endpoint при выборе
// extra-модели.

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
)

// chatUpstream — OpenAI-совместимый upstream: отдаёт список моделей и
// короткий SSE-ответ; запоминает, какая модель запрашивалась.
func chatUpstream(t *testing.T, ids []string) (*httptest.Server, *[]string) {
	t.Helper()
	var mu sync.Mutex
	var asked []string
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			w.Header().Set("Content-Type", "application/json")
			parts := make([]string, len(ids))
			for i, id := range ids {
				parts[i] = fmt.Sprintf(`{"id":%q}`, id)
			}
			fmt.Fprintf(w, `{"object":"list","data":[%s]}`, strings.Join(parts, ","))
		case "/chat/completions":
			var body struct {
				Model string `json:"model"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			asked = append(asked, body.Model)
			mu.Unlock()
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n\n")
			fmt.Fprint(w, "data: [DONE]\n\n")
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(ts.Close)
	return ts, &asked
}

// TestModelsListMergesExtra проверяет, что /api/models отдаёт модели основного
// endpoint с source "local" и модели extra-провайдера с его подписью.
func TestModelsListMergesExtra(t *testing.T) {
	localUp, _ := chatUpstream(t, []string{"qwen3:4b"})
	extraUp, _ := chatUpstream(t, []string{"default-chat", "gpt-4o", "whisper-large-v3-turbo"})

	client := api.New(localUp.URL, "test-key", 5*time.Second)
	cfg := config.Config{
		APIKey:       "test-key",
		BaseURL:      localUp.URL,
		Model:        "qwen3:4b",
		Timeout:      5 * time.Second,
		Models:       []string{"qwen3:4b"},
		ExtraBaseURL: extraUp.URL,
		ExtraAPIKey:  "test-key",
		ExtraLabel:   "gpustack",
	}
	ts := httptest.NewServer(New(client, cfg).Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/api/models")
	if err != nil {
		t.Fatalf("GET /api/models: %v", err)
	}
	defer resp.Body.Close()
	var data struct {
		Models []struct {
			ID     string `json:"id"`
			Source string `json:"source"`
		} `json:"models"`
		Current string `json:"current"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&data); err != nil {
		t.Fatalf("decode: %v", err)
	}

	type row struct{ id, source string }
	var got []row
	for _, m := range data.Models {
		got = append(got, row{m.ID, m.Source})
	}
	want := []row{
		{"qwen3:4b", "local"},
		{"default-chat", "gpustack"},
		{"gpt-4o", "gpustack"}, // не-чат модели отфильтрованы
	}
	if len(got) != len(want) {
		t.Fatalf("models = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("models[%d] = %v, want %v", i, got[i], want[i])
		}
	}
	if data.Current != "qwen3:4b" {
		t.Fatalf("current = %q, want qwen3:4b", data.Current)
	}
}

// TestChatRoutesExtraModel проверяет, что выбор extra-модели уходит на
// extra-эндпоинт, а локальной — на основной.
func TestChatRoutesExtraModel(t *testing.T) {
	localUp, localAsked := chatUpstream(t, []string{"qwen3:4b"})
	extraUp, extraAsked := chatUpstream(t, []string{"default-chat"})

	client := api.New(localUp.URL, "test-key", 5*time.Second)
	cfg := config.Config{
		APIKey:       "test-key",
		BaseURL:      localUp.URL,
		Model:        "qwen3:4b",
		Timeout:      5 * time.Second,
		Models:       []string{"qwen3:4b"},
		ExtraBaseURL: extraUp.URL,
		ExtraAPIKey:  "test-key",
	}
	ts := httptest.NewServer(New(client, cfg).Handler())
	defer ts.Close()

	for _, model := range []string{"default-chat", "qwen3:4b"} {
		resp, err := http.Post(ts.URL+"/api/model", "application/json",
			strings.NewReader(`{"model":"`+model+`"}`))
		if err != nil {
			t.Fatalf("POST /api/model %s: %v", model, err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("POST /api/model %s: HTTP %d", model, resp.StatusCode)
		}
		ch, err := http.Post(ts.URL+"/api/chat", "application/json",
			strings.NewReader(`{"message":"привет"}`))
		if err != nil {
			t.Fatalf("POST /api/chat %s: %v", model, err)
		}
		ch.Body.Close()
	}

	if n := len(*extraAsked); n != 1 || (*extraAsked)[0] != "default-chat" {
		t.Fatalf("extra endpoint asked = %v, want [default-chat]", *extraAsked)
	}
	if n := len(*localAsked); n != 1 || (*localAsked)[0] != "qwen3:4b" {
		t.Fatalf("local endpoint asked = %v, want [qwen3:4b]", *localAsked)
	}
}
