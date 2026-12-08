package server

// Тесты восстановления полного вопроса из истории диалога (ступень
// condense): неполный вопрос («а как это настроить?») нельзя отправлять
// в поиск «как есть» — перед поиском модель видит N последних реплик
// диалога и возвращает самостоятельный поисковый запрос. Ползунок N
// передаётся клиентом в поле "history" запроса чата (0 — выкл).

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
	"ai-chat-go/indexer"
)

// histUpstream — upstream с записью сообщений всех вызовов /chat/completions
// (рерайт/condense и основной чат идут в одну ручку). Ответ — всегда answer.
type histUpstream struct {
	*httptest.Server
	mu                 sync.Mutex
	chatReqs           [][]api.Message
	answer             string
	condenseFails      bool // true — вызов condense отвечает 500 (тест деградации)
	emptyFirstCondense bool // true — первый condense отвечает пустым контентом (тест повтора)
	emptied            bool // пустой ответ уже отдан
}

func newHistUpstream(t *testing.T, answer string) *histUpstream {
	t.Helper()
	up := &histUpstream{answer: answer}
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
			Stream   bool          `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		up.mu.Lock()
		up.chatReqs = append(up.chatReqs, req.Messages)
		up.mu.Unlock()
		if up.condenseFails && isCondense(req.Messages) {
			// Постоянный сбой модели condense (не transient — без ретраев).
			http.Error(w, "boom", http.StatusInternalServerError)
			return
		}
		if up.emptyFirstCondense && isCondense(req.Messages) {
			up.mu.Lock()
			first := !up.emptied
			up.emptied = true
			up.mu.Unlock()
			if first {
				// Reasoning-модель сожгла бюджет: HTTP 200 с пустым контентом.
				writeJSON(w, map[string]any{
					"choices": []map[string]any{{
						"message": map[string]any{"role": "assistant", "content": ""},
					}},
				})
				return
			}
		}
		if req.Stream {
			// Основной чат идёт потоком (SSE) — иначе клиент фиксирует ошибку.
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", up.answer)
			fmt.Fprint(w, "data: [DONE]\n\n")
			return
		}
		writeJSON(w, map[string]any{
			"choices": []map[string]any{{
				"message": map[string]any{"role": "assistant", "content": up.answer},
			}},
		})
	})
	up.Server = httptest.NewServer(mux)
	t.Cleanup(up.Close)
	return up
}

// isCondense — первый вызов с системным промптом condense (а не рерайта
// без истории и не основного чата).
func isCondense(msgs []api.Message) bool {
	return len(msgs) > 0 && msgs[0].Role == "system" &&
		strings.Contains(msgs[0].Content, "восстанови самостоятельный полный вопрос")
}

// newHistServer — веб-чат с SQLite-индексом в tempdir (чанк про теги
// прогонов «Кобальт»), рерайт включён, RewriteHistory — из параметра.
func newHistServer(t *testing.T, up *histUpstream, rewriteHistory int) *httptest.Server {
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
				ID:   "docs/kobalt.md#0",
				Text: "Теги прогонов проекта Кобальт: @smoke — на каждый коммит CI, @nightly — по ночам, @manual — вручную по заявке.",
				Meta: indexer.Metadata{Source: "docs/kobalt.md", Title: "kobalt.md", Section: "Теги прогонов", Strategy: "structure"},
			},
			Vector: []float32{1, 0},
		},
	}
	err = store.SaveSource(indexer.SourceInfo{
		Source: "docs/kobalt.md", Title: "kobalt.md", Strategy: "structure", Model: "test-embed", Dim: 2,
	}, recs)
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
		Rerank:         false,
		RerankModel:    "test-rerank",
		RagTopKBefore:  10,
		RagTopKAfter:   2,
		Rewrite:        true,
		RewriteHistory: rewriteHistory,
	}
	srv := httptest.NewServer(New(client, cfg).Handler())
	t.Cleanup(srv.Close)
	return srv
}

// postChat отправляет сообщение в /api/chat и возвращает текст ответа.
func postChat(t *testing.T, url, body string) string {
	t.Helper()
	resp, err := http.Post(url+"/api/chat", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var sb strings.Builder
	if _, err := io.Copy(&sb, resp.Body); err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /api/chat: %d, body: %s", resp.StatusCode, sb.String())
	}
	return sb.String()
}

// debugRag — блок rag из GET /api/debug.
type debugRag struct {
	Query    string `json:"query"`
	Question string `json:"question"`
	Rewrite  struct {
		Enabled   bool   `json:"enabled"`
		Rewritten bool   `json:"rewritten"`
		Query     string `json:"query"`
		Error     string `json:"error"`
		Condensed bool   `json:"condensed"`
		Replicas  int    `json:"replicas"`
	} `json:"rewrite"`
}

func getDebugRag(t *testing.T, url string) debugRag {
	t.Helper()
	var out struct {
		Rag debugRag `json:"rag"`
	}
	get, err := http.Get(url + "/api/debug")
	if err != nil {
		t.Fatal(err)
	}
	defer get.Body.Close()
	if err := json.NewDecoder(get.Body).Decode(&out); err != nil {
		t.Fatalf("decode debug: %v", err)
	}
	return out.Rag
}

// Главный сценарий: неполный вопрос восстанавливается из истории —
// модель condense получает последние реплики диалога, поиск идёт по
// восстановленному запросу, «Детали» показывают condense-ступень.
func TestChatCondenseRestoresQuestion(t *testing.T) {
	const restored = "теги прогонов Кобальт smoke nightly manual"
	up := newHistUpstream(t, restored)
	ts := newHistServer(t, up, 4)

	// Ход 1: самостоятельный вопрос (истории ещё нет — действует обычный
	// рерайт без истории); ход 2: неполный вопрос «а как это настроить?».
	postChat(t, ts.URL, `{"message":"Какие теги прогонов действуют в проекте Кобальт?","rag":true,"history":4}`)
	postChat(t, ts.URL, `{"message":"а как это настроить?","rag":true,"history":4}`)

	up.mu.Lock()
	reqs := up.chatReqs
	up.mu.Unlock()
	if len(reqs) != 4 {
		t.Fatalf("вызовов /chat/completions = %d, ждём 4 (condense+чат на каждый ход): %+v", len(reqs), reqs)
	}

	// Ход 2, вызов condense: должен содержать реплики первого хода.
	cond := reqs[2]
	if !isCondense(cond) {
		t.Fatalf("третий вызов — не condense: %+v", cond)
	}
	// Хвост: вопрос и ответ первого хода + сам неполный вопрос.
	joined := make([]string, 0, len(cond))
	for _, m := range cond {
		joined = append(joined, m.Role+":"+m.Content)
	}
	all := strings.Join(joined, "\n")
	if !strings.Contains(all, "Какие теги прогонов действуют в проекте Кобальт?") {
		t.Errorf("condense не получил вопрос первого хода:\n%s", all)
	}
	if !strings.Contains(all, restored) {
		t.Errorf("condense не получил ответ ассистента первого хода:\n%s", all)
	}
	last := cond[len(cond)-1]
	if last.Role != "user" || last.Content != "а как это настроить?" {
		t.Errorf("последнее сообщение condense = %+v, ждём неполный вопрос", last)
	}
	// Системных сообщений диалога в хвосте быть не должно (только промпт).
	for i, m := range cond[1:] {
		if m.Role == "system" {
			t.Errorf("в хвосте condense системное сообщение (индекс %d): %+v", i+1, m)
		}
	}

	// Поиск шёл по восстановленному запросу; «Детали» показывают ступень.
	rag := getDebugRag(t, ts.URL)
	if rag.Query != restored {
		t.Errorf("поисковый запрос = %q, ждём восстановленный %q", rag.Query, restored)
	}
	if !rag.Rewrite.Condensed {
		t.Errorf("rewrite.condensed = false, ждём true: %+v", rag.Rewrite)
	}
	if rag.Rewrite.Replicas != 4 {
		t.Errorf("rewrite.replicas = %d, ждём 4", rag.Rewrite.Replicas)
	}
}

// Ползунок в нуле (и переформулировка выключена): поиск идёт по голому
// вопросу, вызовов condense нет.
func TestChatCondenseDisabledSendsBareQuestion(t *testing.T) {
	up := newHistUpstream(t, "любой ответ")
	ts := newHistServer(t, up, 6)

	postChat(t, ts.URL, `{"message":"Какие теги прогонов действуют в проекте Кобальт?","rag":true,"history":0,"rewrite":false}`)
	postChat(t, ts.URL, `{"message":"а как это настроить?","rag":true,"history":0,"rewrite":false}`)

	up.mu.Lock()
	reqs := up.chatReqs
	up.mu.Unlock()
	for i, msgs := range reqs {
		if isCondense(msgs) {
			t.Errorf("вызов %d — condense при history:0 и rewrite:false: %+v", i, msgs)
		}
	}
	rag := getDebugRag(t, ts.URL)
	if rag.Query != "а как это настроить?" {
		t.Errorf("поисковый запрос = %q, ждём голый неполный вопрос", rag.Query)
	}
	if rag.Rewrite.Condensed {
		t.Errorf("rewrite.condensed = true, ждём false: %+v", rag.Rewrite)
	}
}

// Ошибка condense (постоянный сбой модели) деградирует к исходному
// вопросу: поиск не блокируется, в «Деталях» видна ошибка.
func TestChatCondenseErrorDegrades(t *testing.T) {
	up := newHistUpstream(t, "ответ")
	up.condenseFails = true
	ts := newHistServer(t, up, 4)

	// Ход 1 создаёт историю; ход 2 (неполный вопрос) требует condense.
	postChat(t, ts.URL, `{"message":"Какие теги прогонов действуют в проекте Кобальт?","rag":true,"history":4}`)
	postChat(t, ts.URL, `{"message":"а как это настроить?","rag":true,"history":4}`)
	rag := getDebugRag(t, ts.URL)
	if rag.Query != "а как это настроить?" {
		t.Errorf("после ошибки condense запрос = %q, ждём исходный вопрос", rag.Query)
	}
	if rag.Rewrite.Error == "" {
		t.Errorf("ожидали ошибку рерайта в «Деталях», получили %+v", rag.Rewrite)
	}
	if rag.Rewrite.Condensed {
		t.Errorf("rewrite.condensed = true, ждём false (condense упал): %+v", rag.Rewrite)
	}
}

// Пустой ответ condense (reasoning-модель сожгла токенный бюджет) — не
// деградация: вызов повторяется один раз, второй ответ становится
// поисковым запросом (condensed=true, без ошибки в «Деталях»).
func TestChatCondenseRetriesEmptyAnswer(t *testing.T) {
	up := newHistUpstream(t, "карантин теста порог падений проект Кобальт")
	up.emptyFirstCondense = true
	ts := newHistServer(t, up, 4)

	postChat(t, ts.URL, `{"message":"Какие теги прогонов действуют в проекте Кобальт?","rag":true,"history":4}`)
	postChat(t, ts.URL, `{"message":"а как это настроить?","rag":true,"history":4}`)
	rag := getDebugRag(t, ts.URL)
	if rag.Query != "карантин теста порог падений проект Кобальт" {
		t.Errorf("запрос после повтора = %q, ждём ответ второго condense-вызова", rag.Query)
	}
	if !rag.Rewrite.Condensed {
		t.Errorf("rewrite.condensed = false, ждём true (повтор удался): %+v", rag.Rewrite)
	}
	if rag.Rewrite.Error != "" {
		t.Errorf("ожидали пустую ошибку рерайта, получили %q", rag.Rewrite.Error)
	}

	// Condense-вызовов ровно два: первый пустой, второй успешный.
	up.mu.Lock()
	n := 0
	for _, msgs := range up.chatReqs {
		if isCondense(msgs) {
			n++
		}
	}
	up.mu.Unlock()
	if n != 2 {
		t.Errorf("condense-вызовов = %d, ждём 2 (пустой + успешный)", n)
	}
}

// Хвост истории ограничен ползунком: при replicas=1 condense видит только
// последнюю реплику перед вопросом.
func TestChatCondenseTailLimitedByReplicas(t *testing.T) {
	up := newHistUpstream(t, "восстановленный запрос")
	ts := newHistServer(t, up, 1)

	postChat(t, ts.URL, `{"message":"вопрос раз","rag":true,"history":1}`)
	postChat(t, ts.URL, `{"message":"вопрос два","rag":true,"history":1}`)
	postChat(t, ts.URL, `{"message":"а как это настроить?","rag":true,"history":1}`)

	up.mu.Lock()
	reqs := up.chatReqs
	up.mu.Unlock()
	// Ход 3, вызов condense: [system, assistant(ответ хода 2), user(вопрос)].
	var cond []api.Message
	for _, msgs := range reqs {
		if isCondense(msgs) && len(msgs) > 0 && msgs[len(msgs)-1].Content == "а как это настроить?" {
			cond = msgs
		}
	}
	if cond == nil {
		t.Fatalf("condense-вызов для последнего хода не найден: %+v", reqs)
	}
	// system + 1 реплика + вопрос = 3 сообщения.
	if len(cond) != 3 {
		t.Fatalf("сообщений в condense = %d, ждём 3 (system + 1 реплика + вопрос): %+v", len(cond), cond)
	}
	if cond[1].Role != "assistant" {
		t.Errorf("реплика хвоста = %s:%q, ждём ответ ассистента последнего хода", cond[1].Role, cond[1].Content)
	}
}
