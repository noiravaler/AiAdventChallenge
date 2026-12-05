package server

// Тест сценариев истории чата: сохранение текущего диалога отдельным
// сценарием (POST /api/scenarios), список (GET /api/scenarios), запуск —
// текущая история очищается и подставляется сохранённая
// (POST /api/scenarios/run), удаление (DELETE /api/scenarios).

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
)

func newScenarioServer(t *testing.T) *httptest.Server {
	t.Helper()
	upstream := sseUpstream()
	client := api.New(upstream.URL, "test-key", 5*time.Second)
	cfg := config.Config{
		APIKey:      "test-key",
		BaseURL:     upstream.URL,
		Model:       "test-model",
		System:      "be brief",
		Timeout:     5 * time.Second,
		ScenarioDir: filepath.Join(t.TempDir(), "nested", "scenarios"), // MkdirAll создаёт
	}
	ts := httptest.NewServer(New(client, cfg).Handler())
	t.Cleanup(ts.Close)
	return ts
}

func getJSON(t *testing.T, url string, out any) {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET %s: %d", url, resp.StatusCode)
	}
	if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
		t.Fatalf("decode %s: %v", url, err)
	}
}

func postJSONStatus(t *testing.T, url, body string) int {
	t.Helper()
	resp, err := http.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	return resp.StatusCode
}

func TestScenarioSaveRunDelete(t *testing.T) {
	ts := newScenarioServer(t)

	// Два хода диалога: user+assistant на каждый.
	postChat(t, ts.URL, `{"message":"привет"}`)
	postChat(t, ts.URL, `{"message":"как дела"}`)

	// Сохранение сценария.
	resp, err := http.Post(ts.URL+"/api/scenarios", "application/json",
		strings.NewReader(`{"name":"мой сценарий"}`))
	if err != nil {
		t.Fatal(err)
	}
	var saved struct {
		OK    bool   `json:"ok"`
		Name  string `json:"name"`
		Turns int    `json:"turns"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&saved); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !saved.OK || saved.Name != "мой сценарий" || saved.Turns != 4 {
		t.Fatalf("save: status=%d body=%+v, ждём ok с 4 репликами", resp.StatusCode, saved)
	}

	// Список содержит сценарий.
	var list struct {
		Scenarios []struct {
			Name  string `json:"name"`
			Turns int    `json:"turns"`
		} `json:"scenarios"`
	}
	getJSON(t, ts.URL+"/api/scenarios", &list)
	if len(list.Scenarios) != 1 || list.Scenarios[0].Name != "мой сценарий" || list.Scenarios[0].Turns != 4 {
		t.Fatalf("список сценариев: %+v, ждём один сценарий на 4 реплики", list.Scenarios)
	}

	// Очистка истории — история пуста.
	postJSONStatus(t, ts.URL+"/api/reset", `{}`)
	var hist struct {
		Messages []api.Message `json:"messages"`
	}
	getJSON(t, ts.URL+"/api/history", &hist)
	if len(hist.Messages) != 0 {
		t.Fatalf("после reset история = %d сообщений, ждём 0", len(hist.Messages))
	}

	// Запуск сценария: история очищена и подставлена сохранённая.
	if code := postJSONStatus(t, ts.URL+"/api/scenarios/run", `{"name":"мой сценарий"}`); code != http.StatusOK {
		t.Fatalf("run: status=%d, ждём 200", code)
	}
	getJSON(t, ts.URL+"/api/history", &hist)
	if len(hist.Messages) != 4 {
		t.Fatalf("после run история = %d сообщений, ждём 4", len(hist.Messages))
	}
	// Порядок и содержимое: user→assistant на каждый ход.
	want := []struct{ role, contains string }{
		{"user", "привет"},
		{"assistant", "Привет, мир"},
		{"user", "как дела"},
		{"assistant", "Привет, мир"},
	}
	for i, w := range want {
		if hist.Messages[i].Role != w.role || !strings.Contains(hist.Messages[i].Content, w.contains) {
			t.Errorf("сообщение %d: %s/%q, ждём %s с %q",
				i, hist.Messages[i].Role, hist.Messages[i].Content, w.role, w.contains)
		}
	}

	// Сохранение пустой истории — ошибка: сохранять нечего.
	postJSONStatus(t, ts.URL+"/api/reset", `{}`)
	if code := postJSONStatus(t, ts.URL+"/api/scenarios", `{}`); code != http.StatusBadRequest {
		t.Errorf("save пустой истории: status=%d, ждём 400", code)
	}

	// Запуск несуществующего сценария — 404.
	if code := postJSONStatus(t, ts.URL+"/api/scenarios/run", `{"name":"нет такого"}`); code != http.StatusNotFound {
		t.Errorf("run несуществующего: status=%d, ждём 404", code)
	}

	// Удаление сценария.
	req, _ := http.NewRequest(http.MethodDelete,
		ts.URL+"/api/scenarios?name="+url.QueryEscape("мой сценарий"), nil)
	resp2, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Errorf("delete: status=%d, ждём 200", resp2.StatusCode)
	}
	getJSON(t, ts.URL+"/api/scenarios", &list)
	if len(list.Scenarios) != 0 {
		t.Errorf("после удаления в списке %+v, ждём пусто", list.Scenarios)
	}
}

// TestScenarioRunKeepsSystemPrompt — при запуске сценария системное
// сообщение берётся из текущего конфига (в сценарий оно не сохраняется):
// GET /api/history отдаёт только реплики диалога.
func TestScenarioRunKeepsSystemPrompt(t *testing.T) {
	ts := newScenarioServer(t)
	postChat(t, ts.URL, `{"message":"привет"}`)
	if code := postJSONStatus(t, ts.URL+"/api/scenarios", `{"name":"с системным"}`); code != http.StatusOK {
		t.Fatalf("save: %d", code)
	}
	postJSONStatus(t, ts.URL+"/api/reset", `{}`)
	if code := postJSONStatus(t, ts.URL+"/api/scenarios/run", `{"name":"с системным"}`); code != http.StatusOK {
		t.Fatalf("run: %d", code)
	}
	var hist struct {
		Messages []api.Message `json:"messages"`
	}
	getJSON(t, ts.URL+"/api/history", &hist)
	for _, m := range hist.Messages {
		if m.Role == "system" {
			t.Errorf("GET /api/history не должен отдавать системные сообщения: %+v", hist.Messages)
		}
	}
	if len(hist.Messages) != 2 {
		t.Errorf("история после run = %d сообщений, ждём 2 (user+assistant)", len(hist.Messages))
	}
}
