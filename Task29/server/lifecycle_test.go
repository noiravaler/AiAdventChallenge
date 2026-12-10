package server

// Жизненный цикл генерации (Task27): честный отказ второму запросу (409),
// остановка генерации при отключении клиента, статус загрузки модели и
// понятные тексты ошибок.

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// slowUpstream — SSE-апстрим: стримит дельты по одной с паузой, пока его
// контекст не отменён; о старте запроса сообщает в канал. Запросы не к
// /chat/completions (например, проба /api/ps из model-status) получают 404.
func slowUpstream(hit chan<- struct{}, pause time.Duration) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			http.NotFound(w, r)
			return
		}
		fl, _ := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		if hit != nil {
			hit <- struct{}{}
		}
		for i := 0; ; i++ {
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"часть %d \"}}]}\n\n", i)
			if fl != nil {
				fl.Flush()
			}
			select {
			case <-r.Context().Done():
				return
			case <-time.After(pause):
			}
		}
	}))
}

// TestChatBusyReturns409 — второй запрос во время генерации получает
// немедленный 409 с понятным текстом, а не молчаливое ожидание в очереди.
func TestChatBusyReturns409(t *testing.T) {
	hit := make(chan struct{}, 1)
	up := slowUpstream(hit, 300*time.Millisecond)
	defer up.Close()
	ts := newTestServer(t, up.URL)

	// Первый запрос держит слот генерации; его соединение остаётся открытым.
	firstCtx, cancelFirst := context.WithCancel(context.Background())
	defer cancelFirst()
	firstReq, err := http.NewRequestWithContext(firstCtx, http.MethodPost,
		ts.URL+"/api/chat", strings.NewReader(`{"message":"первый"}`))
	if err != nil {
		t.Fatal(err)
	}
	first, err := http.DefaultClient.Do(firstReq)
	if err != nil {
		t.Fatal(err)
	}
	defer first.Body.Close()
	select {
	case <-hit:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream не получил первый запрос")
	}

	second, err := http.Post(ts.URL+"/api/chat", "application/json",
		strings.NewReader(`{"message":"второй"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer second.Body.Close()
	body, _ := io.ReadAll(second.Body)
	if second.StatusCode != http.StatusConflict {
		t.Fatalf("второй запрос: %d, хотим 409, body: %q", second.StatusCode, string(body))
	}
	if !strings.Contains(string(body), "предыдущий запрос") {
		t.Fatalf("текст 409 не объясняет занятость: %q", string(body))
	}
	// Завершаем первый запрос, чтобы httptest.Close не ждал соединения.
	cancelFirst()
}

// TestChatClientDisconnectStopsUpstream — отключение клиента (закрытие
// вкладки, кнопка ⏹) останавливает запрос к модели: апстрим видит отмену
// контекста, а не досчитывает до конца.
func TestChatClientDisconnectStopsUpstream(t *testing.T) {
	upstreamDone := make(chan struct{})
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			http.NotFound(w, r)
			return
		}
		fl, _ := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		go func() {
			<-r.Context().Done()
			close(upstreamDone)
		}()
		for i := 0; ; i++ {
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"часть %d \"}}]}\n\n", i)
			if fl != nil {
				fl.Flush()
			}
			select {
			case <-r.Context().Done():
				return
			case <-time.After(100 * time.Millisecond):
			}
		}
	}))
	defer up.Close()
	ts := newTestServer(t, up.URL)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, ts.URL+"/api/chat",
		strings.NewReader(`{"message":"тест"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	// Читаем первый кусок, затем «уходим» — как закрытие вкладки.
	buf := make([]byte, 64)
	_, _ = resp.Body.Read(buf)
	cancel()

	select {
	case <-upstreamDone:
		// Апстрим остановлен — цель достигнута.
	case <-time.After(3 * time.Second):
		t.Fatal("отключение клиента не остановило генерацию в апстриме")
	}
}

// TestModelStatusEndpoint — GET /api/model-status отражает состояние
// локальной Ollama: доступность и загруженность модели (GET /api/ps).
func TestModelStatusEndpoint(t *testing.T) {
	cases := []struct {
		name      string
		psModels  []string
		reachable bool
		loaded    bool
	}{
		{"модель в памяти", []string{"test-model:latest"}, true, true},
		{"модель не загружена", []string{"other:8b"}, true, false},
		{"сервер не поднят", nil, false, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var fake *httptest.Server
			if tc.reachable {
				fake = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path != "/api/ps" {
						http.NotFound(w, r)
						return
					}
					type pm struct {
						Name string `json:"name"`
					}
					models := make([]pm, 0, len(tc.psModels))
					for _, n := range tc.psModels {
						models = append(models, pm{Name: n})
					}
					w.Header().Set("Content-Type", "application/json")
					_ = json.NewEncoder(w).Encode(map[string]any{"models": models})
				}))
				defer fake.Close()
			} else {
				fake = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
				fake.Close() // адрес есть — сервера нет
			}
			t.Setenv("AI_OLLAMA_URL", fake.URL)

			ts := newTestServer(t, sseUpstream().URL)
			resp, err := http.Get(ts.URL + "/api/model-status")
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("GET /api/model-status: %d", resp.StatusCode)
			}
			var st struct {
				Local     bool   `json:"local"`
				Reachable bool   `json:"reachable"`
				Loaded    bool   `json:"loaded"`
				Model     string `json:"model"`
			}
			if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
				t.Fatal(err)
			}
			if !st.Local {
				t.Fatalf("локальный endpoint не распознан: %+v", st)
			}
			if st.Model != "test-model" {
				t.Fatalf("model = %q, хотим test-model", st.Model)
			}
			if st.Reachable != tc.reachable {
				t.Fatalf("reachable = %v, хотим %v", st.Reachable, tc.reachable)
			}
			if st.Loaded != tc.loaded {
				t.Fatalf("loaded = %v, хотим %v", st.Loaded, tc.loaded)
			}
		})
	}
}

// TestFriendlyErrorMapping — характерные сбои локальной модели переводятся
// в понятные пользователю сообщения.
func TestFriendlyErrorMapping(t *testing.T) {
	cases := []struct {
		name string
		err  string
		want string
	}{
		{"модель не выгружена", `model "qwen3" not found, try pulling it first`, "не найдена"},
		{"не хватает памяти", `model requires more system memory than is available`, "памяти"},
		{"сервер не поднят", `Post "http://localhost:11434/v1/chat/completions": dial tcp: connect: connection refused`, "недоступен"},
		{"неизвестная ошибка остаётся как есть", "что-то совсем другое", "что-то совсем другое"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := friendlyError(fmt.Errorf("%s", tc.err), "qwen3")
			if !strings.Contains(got, tc.want) {
				t.Fatalf("friendlyError(%q) = %q, нет подстроки %q", tc.err, got, tc.want)
			}
		})
	}
}
