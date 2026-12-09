package server

// Тесты RAG-ответов: вопрос → поиск релевантных чанков в индексе →
// объединение с вопросом → запрос к модели. Индекс — JSON-файл во
// временном каталоге; upstream обслуживает и /embeddings, и /chat/completions.

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
	"ai-chat-go/indexer"
	"ai-chat-go/tools"
)

// ragUpstream — OpenAI-совместимый endpoint: /embeddings всегда возвращает
// вектор [1,0] (скалярное произведение с [1,0] индекса = 1.0), а тело
// /chat/completions записывается в chatBody для проверки дополнения.
func ragUpstream(chatBody *string, embedCalls *int) *httptest.Server {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /chat/completions", func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		*chatBody = string(b)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ответ по контексту\"}}]}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	})
	mux.HandleFunc("POST /embeddings", func(w http.ResponseWriter, r *http.Request) {
		*embedCalls++
		var req struct {
			Input []string `json:"input"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		data := make([]map[string]any, 0, len(req.Input))
		for i := range req.Input {
			data = append(data, map[string]any{"index": i, "embedding": []float32{1, 0}})
		}
		writeJSON(w, map[string]any{"data": data})
	})
	return httptest.NewServer(mux)
}

// newRAGServer поднимает веб-чат с RAG-конфигом и JSON-индексом в tempdir
// (withIndex=false — пустой индекс, файла нет).
func newRAGServer(t *testing.T, upstreamURL string, withIndex bool) *httptest.Server {
	t.Helper()
	dir := t.TempDir()
	db := filepath.Join(dir, "index.json")
	if withIndex {
		store, err := indexer.OpenStore("json", db)
		if err != nil {
			t.Fatal(err)
		}
		rec := indexer.Record{
			Chunk: indexer.Chunk{
				ID:   "docs/guide.md#0",
				Text: "Проект собирается командой make build.",
				Meta: indexer.Metadata{Source: "docs/guide.md", Title: "guide.md", Section: "Сборка", Strategy: "structure"},
			},
			Vector: []float32{1, 0}, // нормализован; совпадает с вектором запроса
		}
		err = store.SaveSource(indexer.SourceInfo{
			Source: "docs/guide.md", Title: "guide.md", Strategy: "structure", Model: "test-embed", Dim: 2,
		}, []indexer.Record{rec})
		store.Close()
		if err != nil {
			t.Fatal(err)
		}
	}
	client := api.New(upstreamURL, "test-key", 5*time.Second)
	cfg := config.Config{
		APIKey:      "test-key",
		BaseURL:     upstreamURL,
		Model:       "test-model",
		System:      "be brief",
		Timeout:     5 * time.Second,
		EmbedModel:  "test-embed",
		IndexStore:  "json",
		IndexDB:     db,
		IndexTopK:   3,
		RagTopK:     3,
		RagMinScore: 0.5,
		RagMaxChars: 4000,
	}
	srv := httptest.NewServer(New(client, cfg).Handler())
	t.Cleanup(srv.Close)
	return srv
}

// mustGet GET-ит URL и возвращает тело для декодирования.
func mustGet(t *testing.T, url string) io.ReadCloser {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		t.Fatalf("GET %s: %d", url, resp.StatusCode)
	}
	return resp.Body
}

// Пустой индекс: поиск не делает сетевых вызовов эмбеддингов, а модели
// уходит принудительная инструкция «не знаю» (релевантность ниже порога —
// ассистент обязан признать отсутствие ответа и попросить уточнение).
func TestRAGEmptyIndexSkipsEmbeddings(t *testing.T) {
	var chatBody string
	embedCalls := 0
	up := ragUpstream(&chatBody, &embedCalls)
	defer up.Close()
	ts := newRAGServer(t, up.URL, false)

	resp, err := http.Post(ts.URL+"/api/chat", "application/json",
		strings.NewReader(`{"message":"что тут по сборке?","rag":true}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat status = %d", resp.StatusCode)
	}
	if embedCalls != 0 {
		t.Fatalf("embeddings called %d times on empty index, want 0", embedCalls)
	}
	if strings.Contains(chatBody, "Контекст:") {
		t.Fatal("empty index must not augment the question with context")
	}
	for _, want := range []string{
		"Не знаю",
		"не найдено релевантных фрагментов",
		"попроси пользователя уточнить",
		"Вопрос: что тут по сборке?",
	} {
		if !strings.Contains(chatBody, want) {
			t.Fatalf("chat request misses %q:\n%s", want, chatBody)
		}
	}

	var dbg map[string]any
	if err := json.NewDecoder(mustGet(t, ts.URL+"/api/debug")).Decode(&dbg); err != nil {
		t.Fatal(err)
	}
	rag, _ := dbg["rag"].(map[string]any)
	if rag == nil {
		t.Fatal("debug must contain rag info")
	}
	if note, _ := rag["note"].(string); !strings.Contains(note, "не найдено") {
		t.Fatalf("rag note = %q", note)
	}
	if no, _ := rag["no_answer"].(bool); !no {
		t.Fatalf("rag no_answer = %v, want true", rag["no_answer"])
	}
}

// Релевантность ниже порога при непустом индексе: единственный чанк
// ортогонален запросу (cosine 0 < RagMinScore 0.5), порог отсекает его —
// модели уходит инструкция «не знаю», а не вопрос без контекста. Порог
// cosine без реранкера действует в чисто векторном режиме (lex:false):
// у хитов гибрида шкалы несопоставимы.
func TestRAGBelowThresholdSaysDontKnow(t *testing.T) {
	var chatBody string
	embedCalls := 0
	up := ragUpstream(&chatBody, &embedCalls)
	defer up.Close()

	// Индекс с одним чанком, вектор которого ортогонален вектору запроса
	// (запрос всегда [1,0], чанк [0,1] → cosine 0).
	dir := t.TempDir()
	db := filepath.Join(dir, "index.json")
	store, err := indexer.OpenStore("json", db)
	if err != nil {
		t.Fatal(err)
	}
	rec := indexer.Record{
		Chunk: indexer.Chunk{
			ID:   "docs/other.md#0",
			Text: "Совершенно другой текст про кухни и рецепты.",
			Meta: indexer.Metadata{Source: "docs/other.md", Title: "other.md", Section: "Кухни", Strategy: "structure"},
		},
		Vector: []float32{0, 1},
	}
	if err := store.SaveSource(indexer.SourceInfo{
		Source: "docs/other.md", Title: "other.md", Strategy: "structure", Model: "test-embed", Dim: 2,
	}, []indexer.Record{rec}); err != nil {
		t.Fatal(err)
	}
	store.Close()

	client := api.New(up.URL, "test-key", 5*time.Second)
	cfg := config.Config{
		APIKey: "test-key", BaseURL: up.URL, Model: "test-model", Timeout: 5 * time.Second,
		EmbedModel: "test-embed", IndexStore: "json", IndexDB: db,
		IndexTopK: 3, RagTopK: 3, RagMinScore: 0.5, RagMaxChars: 4000,
	}
	ts := httptest.NewServer(New(client, cfg).Handler())
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/api/chat", "application/json",
		strings.NewReader(`{"message":"как собрать проект?","rag":true,"lex":false}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if strings.Contains(chatBody, "Контекст:") {
		t.Fatalf("below-threshold hit must not reach the model as context:\n%s", chatBody)
	}
	for _, want := range []string{"Не знаю", "Вопрос: как собрать проект?"} {
		if !strings.Contains(chatBody, want) {
			t.Fatalf("chat request misses %q:\n%s", want, chatBody)
		}
	}
}

// Полный прогон: вопрос дополнен контекстом из индекса, история хранит
// чистый вопрос, «Детали» показывают найденные чанки.
func TestRAGAugmentsChatQuestion(t *testing.T) {
	var chatBody string
	embedCalls := 0
	up := ragUpstream(&chatBody, &embedCalls)
	defer up.Close()
	ts := newRAGServer(t, up.URL, true)

	resp, err := http.Post(ts.URL+"/api/chat", "application/json",
		strings.NewReader(`{"message":"как собрать проект?","rag":true}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat status = %d", resp.StatusCode)
	}
	if embedCalls == 0 {
		t.Fatal("embeddings endpoint was not called")
	}
	for _, want := range []string{
		"Контекст:",
		"[1] docs/guide.md · Сборка · id docs/guide.md#0",
		"Проект собирается командой make build.",
		"Вопрос: как собрать проект?",
		// Структурированный ответ: ответ → источники → цитаты.
		"«Источники»",
		"«Цитаты»",
		"chunk_id",
	} {
		if !strings.Contains(chatBody, want) {
			t.Fatalf("chat request misses %q:\n%s", want, chatBody)
		}
	}
	// История хранит чистый вопрос: /api/history не содержит контекст.
	var hist struct {
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	if err := json.NewDecoder(mustGet(t, ts.URL+"/api/history")).Decode(&hist); err != nil {
		t.Fatal(err)
	}
	for _, m := range hist.Messages {
		if strings.Contains(m.Content, "Контекст:") {
			t.Fatalf("history leaked the augmented prompt: %q", m.Content)
		}
	}

	var dbg map[string]any
	if err := json.NewDecoder(mustGet(t, ts.URL+"/api/debug")).Decode(&dbg); err != nil {
		t.Fatal(err)
	}
	rag, _ := dbg["rag"].(map[string]any)
	if rag == nil {
		t.Fatal("debug must contain rag info")
	}
	if n, _ := rag["chunks"].(float64); n != 1 {
		t.Fatalf("rag chunks = %v, want 1", rag["chunks"])
	}
}

// Тумблер UI перекрывает конфиг: rag:false отключает дополнение, даже если
// индекс полон.
func TestRAGToggleOverridesConfig(t *testing.T) {
	var chatBody string
	embedCalls := 0
	up := ragUpstream(&chatBody, &embedCalls)
	defer up.Close()
	ts := newRAGServer(t, up.URL, true)

	if _, err := http.Post(ts.URL+"/api/chat", "application/json",
		strings.NewReader(`{"message":"как собрать проект?","rag":false}`)); err != nil {
		t.Fatal(err)
	}
	if embedCalls != 0 {
		t.Fatalf("rag:false must skip search, embeddings called %d times", embedCalls)
	}
	if strings.Contains(chatBody, "Контекст:") {
		t.Fatal("rag:false must not augment the question")
	}
}

// chatToolNames извлекает имена инструментов из последнего тела запроса к
// /chat/completions.
func chatToolNames(t *testing.T, chatBody string) []string {
	t.Helper()
	var body struct {
		Tools []struct {
			Function struct {
				Name string `json:"name"`
			} `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal([]byte(chatBody), &body); err != nil {
		t.Fatalf("chat body: %v\n%s", err, chatBody)
	}
	names := make([]string, 0, len(body.Tools))
	for _, tl := range body.Tools {
		names = append(names, tl.Function.Name)
	}
	return names
}

func hasTool(names []string, want string) bool {
	for _, n := range names {
		if n == want {
			return true
		}
	}
	return false
}

// При выключенном RAG модель не видит search_index (в tools запроса его нет),
// при включённом — инструмент присутствует.
func TestRAGOffHidesSearchIndexTool(t *testing.T) {
	tools.SetIndexSearch(func(_ context.Context, _ string, _ int) (string, error) { return "", nil })
	t.Cleanup(func() { tools.SetIndexSearch(nil) })

	var chatBody string
	embedCalls := 0
	up := ragUpstream(&chatBody, &embedCalls)
	defer up.Close()
	ts := newRAGServer(t, up.URL, true)

	post := func(rag string) []string {
		t.Helper()
		if _, err := http.Post(ts.URL+"/api/chat", "application/json",
			strings.NewReader(`{"message":"как собрать проект?","rag":`+rag+`}`)); err != nil {
			t.Fatal(err)
		}
		return chatToolNames(t, chatBody)
	}

	if names := post("false"); hasTool(names, "search_index") {
		t.Fatalf("rag:false must hide search_index, tools = %v", names)
	}
	if names := post("true"); !hasTool(names, "search_index") {
		t.Fatalf("rag:true must expose search_index, tools = %v", names)
	}
}
