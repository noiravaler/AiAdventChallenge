package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// fakeOllama — имитация native API Ollama для тестов тумблера: /api/ps
// (список загруженных моделей) и /api/generate (keep_alive > 0 — загрузка,
// 0 — выгрузка). Режим down (200 + не-JSON на /api/ps) имитирует
// «сервер не отвечает»: ollamaLoadState трактует нечитаемый ответ как
// недоступность, а не как «модель не загружена».
type fakeOllama struct {
	srv       *httptest.Server
	down      atomic.Bool
	loaded    atomic.Bool
	genCalls  atomic.Int32
	lastModel atomic.Value // string
}

func newFakeOllama(t *testing.T) *fakeOllama {
	t.Helper()
	f := &fakeOllama{}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/generate", func(w http.ResponseWriter, r *http.Request) {
		if f.down.Load() {
			w.WriteHeader(http.StatusInternalServerError)
			fmt.Fprintln(w, "boom")
			return
		}
		var body struct {
			Model     string `json:"model"`
			KeepAlive any    `json:"keep_alive"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		f.genCalls.Add(1)
		f.lastModel.Store(body.Model)
		// keep_alive приходит числом (0 = выгрузить) или строкой ("30m").
		unload := false
		if v, ok := body.KeepAlive.(float64); ok && v == 0 {
			unload = true
		}
		f.loaded.Store(!unload)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"model": body.Model, "done": true})
	})
	mux.HandleFunc("GET /api/ps", func(w http.ResponseWriter, r *http.Request) {
		if f.down.Load() {
			// Не-JSON при 200: ollamaLoadState считает сервер недоступным.
			w.Header().Set("Content-Type", "text/plain")
			fmt.Fprintln(w, "not-json")
			return
		}
		models := []any{}
		if f.loaded.Load() {
			models = append(models, map[string]any{"name": "test-model"})
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"models": models})
	})
	f.srv = httptest.NewServer(mux)
	t.Cleanup(f.srv.Close)
	return f
}

func postLocalModel(t *testing.T, tsURL, body string) (int, string) {
	t.Helper()
	resp, err := http.Post(tsURL+"/api/local-model", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return resp.StatusCode, string(raw)
}

func TestLocalModelToggleLoadUnload(t *testing.T) {
	f := newFakeOllama(t)
	t.Setenv("AI_OLLAMA_URL", f.srv.URL)
	ts := newTestServer(t, "http://unused-upstream")

	// ВКЛ: модель загружается в память (POST /api/generate с keep_alive).
	code, body := postLocalModel(t, ts.URL, `{"enabled":true}`)
	if code != http.StatusOK {
		t.Fatalf("enable: HTTP %d: %s", code, body)
	}
	var st modelStatus
	if err := json.Unmarshal([]byte(body), &st); err != nil {
		t.Fatalf("decode status: %v (%s)", err, body)
	}
	if !st.Loaded || !st.Reachable {
		t.Fatalf("loaded/reachable after enable: %+v", st)
	}
	if f.genCalls.Load() != 1 {
		t.Fatalf("generate calls after enable: %d", f.genCalls.Load())
	}
	if m, _ := f.lastModel.Load().(string); m != "test-model" {
		t.Fatalf("generate model = %q", m)
	}

	// Повторное ВКЛ — идемпотентно (уже в памяти, без новых вызовов).
	if code, _ := postLocalModel(t, ts.URL, `{"enabled":true}`); code != http.StatusOK {
		t.Fatalf("re-enable: HTTP %d", code)
	}
	if f.genCalls.Load() != 1 {
		t.Fatalf("re-enable must be a no-op, generate calls: %d", f.genCalls.Load())
	}

	// ВЫКЛ: модель выгружается (generate с keep_alive 0).
	code, body = postLocalModel(t, ts.URL, `{"enabled":false}`)
	if code != http.StatusOK {
		t.Fatalf("disable: HTTP %d: %s", code, body)
	}
	if err := json.Unmarshal([]byte(body), &st); err != nil {
		t.Fatalf("decode status: %v (%s)", err, body)
	}
	if st.Loaded {
		t.Fatalf("loaded after disable: %+v", st)
	}
	if f.genCalls.Load() != 2 {
		t.Fatalf("generate calls after disable: %d", f.genCalls.Load())
	}
}

func TestLocalModelToggleOnServerDownNoStarter(t *testing.T) {
	t.Setenv("AI_OLLAMA_URL", "http://127.0.0.1:1") // заведомо мёртвый порт
	ts := newTestServer(t, "http://unused-upstream")

	code, body := postLocalModel(t, ts.URL, `{"enabled":true}`)
	if code != http.StatusBadGateway {
		t.Fatalf("enable with dead ollama: HTTP %d: %s", code, body)
	}
	if !strings.Contains(body, "недоступен") {
		t.Fatalf("error text missing «недоступен»: %s", body)
	}
}

func TestLocalModelToggleOnStartsServer(t *testing.T) {
	f := newFakeOllama(t)
	f.down.Store(true) // сервер «не отвечает»
	t.Setenv("AI_OLLAMA_URL", f.srv.URL)

	var started atomic.Bool
	ts := newTestServer(t, "http://unused-upstream", WithOllamaControl(func(ctx context.Context) error {
		started.Store(true)
		f.down.Store(false) // ensureOllama поднял сервер
		return nil
	}, nil))

	code, body := postLocalModel(t, ts.URL, `{"enabled":true}`)
	if code != http.StatusOK {
		t.Fatalf("enable via starter: HTTP %d: %s", code, body)
	}
	var st modelStatus
	if err := json.Unmarshal([]byte(body), &st); err != nil {
		t.Fatalf("decode status: %v (%s)", err, body)
	}
	if !started.Load() {
		t.Fatal("starter was not called for unreachable server")
	}
	if !st.Loaded {
		t.Fatalf("loaded after start: %+v", st)
	}
}

// TestLocalModelToggleOffStopsProcess — ВЫКЛ останавливает процесс ollama
// serve (stop-колбэк), а не только выгружает модель из памяти.
func TestLocalModelToggleOffStopsProcess(t *testing.T) {
	f := newFakeOllama(t)
	f.loaded.Store(true)
	t.Setenv("AI_OLLAMA_URL", f.srv.URL)

	var stopped atomic.Bool
	ts := newTestServer(t, "http://unused-upstream", WithOllamaControl(nil, func() {
		stopped.Store(true)
		f.down.Store(true) // процесс убит: сервер перестаёт отвечать
	}))

	code, body := postLocalModel(t, ts.URL, `{"enabled":false}`)
	if code != http.StatusOK {
		t.Fatalf("disable: HTTP %d: %s", code, body)
	}
	if !stopped.Load() {
		t.Fatal("stop callback was not called on disable")
	}
	var st modelStatus
	if err := json.Unmarshal([]byte(body), &st); err != nil {
		t.Fatalf("decode status: %v (%s)", err, body)
	}
	if st.Reachable || st.Loaded {
		t.Fatalf("server must be unreachable after disable: %+v", st)
	}
}

// TestLocalModelToggleOffFallbackUnload — чужой Ollama (stop-колбэк не
// останавливает процесс): тумблер хотя бы выгружает модель из памяти.
func TestLocalModelToggleOffFallbackUnload(t *testing.T) {
	f := newFakeOllama(t)
	f.loaded.Store(true)
	t.Setenv("AI_OLLAMA_URL", f.srv.URL)

	ts := newTestServer(t, "http://unused-upstream", WithOllamaControl(nil, func() {
		// Чужой процесс остановить нельзя — ничего не делаем.
	}))

	code, body := postLocalModel(t, ts.URL, `{"enabled":false}`)
	if code != http.StatusOK {
		t.Fatalf("disable: HTTP %d: %s", code, body)
	}
	if f.loaded.Load() {
		t.Fatal("model must be unloaded when the process cannot be stopped")
	}
	if f.genCalls.Load() != 1 { // одна выгрузка keep_alive:0, без загрузок
		t.Fatalf("generate calls: %d", f.genCalls.Load())
	}
	_ = body
}

// TestChatRejectedWhenLocalModelStopped — чат при остановленном тумблером
// сервере отклоняется сразу и честно (503), а не висит до таймаута.
func TestChatRejectedWhenLocalModelStopped(t *testing.T) {
	t.Setenv("AI_OLLAMA_URL", "http://127.0.0.1:1") // заведомо мёртвый порт
	ts := newTestServer(t, "http://unused-upstream")

	resp, err := http.Post(ts.URL+"/api/chat", "application/json", strings.NewReader(`{"message":"привет"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status = %d, want 503 (body %s)", resp.StatusCode, raw)
	}
	if !strings.Contains(string(raw), "локальная модель выключена") {
		t.Fatalf("error text missing: %s", raw)
	}
}

// TestLocalModelToggleStopsGeneration — тумблер ВЫКЛ во время генерации:
// эмуляция падения модели. Ответ должен завершиться маркером
// «[ошибка: …]» с честной причиной, а апстрим — увидеть отмену контекста.
func TestLocalModelToggleStopsGeneration(t *testing.T) {
	f := newFakeOllama(t)
	t.Setenv("AI_OLLAMA_URL", f.srv.URL)

	upstreamDone := make(chan struct{})
	us := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Только chat/completions: побочные запросы (/api/ps и т.п.)
		// не должны попадать в этот счётчик (см. lifecycle_test.go).
		if r.URL.Path != "/chat/completions" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fl, _ := w.(http.Flusher)
		for i := 0; ; i++ {
			select {
			case <-r.Context().Done():
				close(upstreamDone)
				return
			default:
			}
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"часть %d \"}}]}\n\n", i)
			if fl != nil {
				fl.Flush()
			}
			time.Sleep(80 * time.Millisecond)
		}
	}))
	defer us.Close()
	ts := newTestServer(t, us.URL)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		ts.URL+"/api/chat", strings.NewReader(`{"message":"длинный ответ","timeout":20}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	type chatResult struct {
		body string
		err  error
	}
	chatc := make(chan chatResult, 1)
	go func() {
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			chatc <- chatResult{err: err}
			return
		}
		defer resp.Body.Close()
		raw, err := io.ReadAll(resp.Body)
		chatc <- chatResult{body: string(raw), err: err}
	}()

	// Ждём, пока генерация начнёт отдавать текст (апстрим шлёт дельты
	// каждые 80 мс), затем выключаем тумблер.
	time.Sleep(600 * time.Millisecond)
	code, body := postLocalModel(t, ts.URL, `{"enabled":false}`)
	if code != http.StatusOK {
		t.Fatalf("toggle off during generation: HTTP %d: %s", code, body)
	}

	select {
	case res := <-chatc:
		if res.err != nil {
			t.Fatalf("chat request: %v", res.err)
		}
		if !strings.Contains(res.body, "[ошибка:") {
			t.Fatalf("chat response must end with error marker, got %q", res.body)
		}
		if !strings.Contains(res.body, "выключена тумблером") {
			t.Fatalf("chat response must explain the toggle stop, got %q", res.body)
		}
		if !strings.Contains(res.body, "часть 0") {
			t.Fatalf("partial answer must survive before the error, got %q", res.body)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("chat request did not finish after toggle off")
	}

	// Апстрим должен увидеть отмену (модель реально перестала генерировать).
	select {
	case <-upstreamDone:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream did not observe cancellation")
	}
}
