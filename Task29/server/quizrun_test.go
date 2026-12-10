package server

// Тесты раннера контрольных вопросов (POST /api/quizrun) и окна истории:
// A/B по бюджетам контекста, счёт ретраев, сохранность истории чата.

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
	"ai-chat-go/indexer"
)

// quizRunUpstream — чат-модель отвечает одним и тем же ответом; сверка
// (второй вызов, с quizValidatePrompt) — всегда верный JSON-вердикт.
func quizRunUpstream(t *testing.T, answer string) *httptest.Server {
	t.Helper()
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
	mux.HandleFunc("POST /chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []api.Message `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		content := answer
		if len(req.Messages) > 0 && strings.Contains(req.Messages[0].Content, "строгий проверяющий") {
			content = `{"correct": true, "comment": "совпадает по смыслу"}`
		}
		writeJSON(w, map[string]any{
			"choices": []map[string]any{{
				"message": map[string]any{"role": "assistant", "content": content},
			}},
		})
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

// newQuizRunServer — веб-сервер с индексом из одного чанка и лимитом 1
// вопрос (полный ragQuiz прогонять не нужно — механика та же).
func newQuizRunServer(t *testing.T, up *httptest.Server, ragMaxChars int) *httptest.Server {
	t.Helper()
	dir := t.TempDir()
	db := filepath.Join(dir, "index.db")
	store, err := indexer.OpenStore("sqlite", db)
	if err != nil {
		t.Fatal(err)
	}
	recs := []indexer.Record{{
		Chunk: indexer.Chunk{
			ID:   "docs/k.md#0",
			Text: "Теги прогонов проекта Кобальт: @smoke — на каждый коммит CI, @nightly — по ночам.",
			Meta: indexer.Metadata{Source: "docs/k.md", Title: "k.md", Section: "Теги"},
		},
		Vector: []float32{1, 0},
	}}
	if err := store.SaveSource(indexer.SourceInfo{
		Source: "docs/k.md", Title: "k.md", Strategy: "structure", Model: "test-embed", Dim: 2,
	}, recs); err != nil {
		t.Fatal(err)
	}
	store.Close()
	cfg := config.Config{
		APIKey: "k", BaseURL: up.URL, Model: "m", Timeout: 5 * time.Second,
		EmbedModel: "test-embed", IndexStore: "sqlite", IndexDB: db,
		IndexTopK: 3, RagTopK: 3, RagTopKBefore: 5, RagTopKAfter: 2,
		RagMaxChars: ragMaxChars, Rerank: false, RewriteHistory: 0,
	}
	srv := httptest.NewServer(New(api.New(up.URL, "k", 5*time.Second), cfg).Handler())
	t.Cleanup(srv.Close)
	return srv
}

// Прогон: вопросы идут через RAG, вердикт валидируется со схемой,
// счётчики ретраев в item и summary, история чата не трогается.
func TestQuizRun(t *testing.T) {
	up := quizRunUpstream(t, "Ответ по документации.")
	srv := newQuizRunServer(t, up, 4000)

	resp, err := http.Post(srv.URL+"/api/quizrun", "application/json", strings.NewReader(`{"limit":2,"budgets":[4000,1500]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d: %s", resp.StatusCode, mustRead(t, resp))
	}
	var body struct {
		Runs []quizRun `json:"runs"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		t.Fatal(err)
	}
	if len(body.Runs) != 2 {
		t.Fatalf("хотели 2 бюджета, получили %d", len(body.Runs))
	}
	for i, run := range body.Runs {
		want := []int{4000, 1500}[i]
		if run.BudgetChars != want {
			t.Fatalf("бюджет %d, хотели %d", run.BudgetChars, want)
		}
		if len(run.Items) != 2 {
			t.Fatalf("хотели 2 вопроса, получили %d", len(run.Items))
		}
		for _, item := range run.Items {
			if item.Error != "" {
				t.Fatalf("ошибка вопроса %q: %s", item.Question, item.Error)
			}
			if !item.Correct {
				t.Fatalf("вердикт должен быть верным: %+v", item)
			}
			if item.Chunks == 0 {
				t.Fatalf("RAG не нашёл чанков: %+v", item)
			}
			if item.Calls == 0 || item.FormatRetries != 0 {
				t.Fatalf("счётчики сверки: %+v", item)
			}
		}
		if run.Summary.Total != 2 || run.Summary.Correct != 2 || run.Summary.FormatRetries != 0 {
			t.Fatalf("summary: %+v", run.Summary)
		}
	}
}

// Бюджет-перекрытие реально доходит до сборки контекста: под бюджетом 1500
// длинный чанк обрезается (Clipped>0) или контекст меньше полного.
func TestQuizRunBudgetAffectsContext(t *testing.T) {
	up := quizRunUpstream(t, "Ответ.")
	srv := newQuizRunServer(t, up, 100000)

	resp, err := http.Post(srv.URL+"/api/quizrun", "application/json", strings.NewReader(`{"limit":1,"budgets":[300]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var body struct {
		Runs []quizRun `json:"runs"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&body)
	if len(body.Runs) != 1 || len(body.Runs[0].Items) != 1 {
		t.Fatalf("структура прогона: %+v", body)
	}
	item := body.Runs[0].Items[0]
	if item.Error != "" {
		t.Fatalf("ошибка: %s", item.Error)
	}
	if item.ContextChars > 300 || !item.Fit {
		t.Fatalf("бюджет 300 не применился: chars=%d fit=%v", item.ContextChars, item.Fit)
	}
}

// Окно истории: старые реплики выбрасываются, вопрос и система остаются.
func TestHistoryWindow(t *testing.T) {
	msgs := []api.Message{
		api.SystemMessage("sys"),
		api.UserMessage(strings.Repeat("а", 8000)), // ~4000 токенов
		api.AssistantMessage(strings.Repeat("b", 8000)),
		api.UserMessage("вопрос"),
	}
	out, dropped, tokens := historyWindow(msgs, 3000)
	if dropped != 2 || tokens > 3000+4000 {
		t.Fatalf("dropped=%d tokens=%d", dropped, tokens)
	}
	if out[0].Role != "system" || out[0].Content != "sys" {
		t.Fatalf("системное сообщение потеряно: %+v", out[0])
	}
	if out[len(out)-1].Content != "вопрос" {
		t.Fatalf("текущий вопрос потерян: %+v", out)
	}
	// Без бюджета — без выбросов.
	out2, dropped2, _ := historyWindow(msgs, 0)
	if dropped2 != 0 || len(out2) != len(msgs) {
		t.Fatalf("histMaxTokens=0 должен отключать окно: dropped=%d", dropped2)
	}
	// Всё влезает — выбросов нет.
	out3, dropped3, _ := historyWindow(msgs, 100000)
	if dropped3 != 0 || len(out3) != len(msgs) {
		t.Fatalf("всё должно влезть: dropped=%d", dropped3)
	}
}

func mustRead(t *testing.T, resp *http.Response) string {
	t.Helper()
	var buf [512]byte
	n, _ := resp.Body.Read(buf[:])
	return fmt.Sprintf("%s", buf[:n])
}

// Вердикт без поля correct — schema-нарушение: форматный ретрай, потом
// успешный вердикт (validateAnswer возвращает correct=true и счётчики).
func TestValidateAnswerRetryOnMissingField(t *testing.T) {
	var calls int32
	mux := http.NewServeMux()
	mux.HandleFunc("POST /chat/completions", func(w http.ResponseWriter, _ *http.Request) {
		if atomic.AddInt32(&calls, 1) == 1 {
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"{\"comment\": \"без correct\"}"}}]}`)
			return
		}
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"{\"correct\": false, \"comment\": \"не хватает фактов\"}"}}]}`)
	})
	up := httptest.NewServer(mux)
	defer up.Close()
	s := New(api.New(up.URL, "k", 5*time.Second), config.Config{BaseURL: up.URL, Model: "m", Timeout: 5 * time.Second})

	correct, comment, stats, err := s.validateAnswer(context.Background(), "ответ", "ожидание")
	if err != nil {
		t.Fatalf("не ждали ошибки: %v", err)
	}
	if correct || comment != "не хватает фактов" {
		t.Fatalf("вердикт: correct=%v comment=%q", correct, comment)
	}
	if stats.FormatRetries != 1 || stats.Calls != 2 {
		t.Fatalf("счётчики: %+v", stats)
	}
}
