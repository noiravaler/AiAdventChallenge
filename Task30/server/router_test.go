// Тесты двухмодельного роутера (Task30): классификатор маршрута в коде,
// офлайн-поведение (прокси недоступен → только локальная модель) и
// HTTP-ручки статуса/режима.
package server

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
)

func TestRouteTargetRules(t *testing.T) {
	longMsg := strings.Repeat("а", 12000) // ~3000 токенов при len/4
	tests := []struct {
		name      string
		q         routeQuery
		enabled   bool
		mode      string
		longCtx   int
		cloudUp   bool
		wantTgt   string
		wantLocal bool // точная причина не проверяется, кроме помеченных
	}{
		{
			name: "роутер выключен", q: routeQuery{message: "привет"},
			enabled: false, mode: "auto", longCtx: 3000, cloudUp: true,
			wantTgt: targetLocal,
		},
		{
			name: "local_only", q: routeQuery{message: "сложный анализ"},
			enabled: true, mode: "local_only", longCtx: 3000, cloudUp: true,
			wantTgt: targetLocal,
		},
		{
			name: "офлайн: прокси недоступен", q: routeQuery{message: "сложный анализ"},
			enabled: true, mode: "auto", longCtx: 3000, cloudUp: false,
			wantTgt: targetLocal,
		},
		{
			name: "приватные данные RAG", q: routeQuery{message: "привет", ragOn: true, chunks: 3},
			enabled: true, mode: "auto", longCtx: 3000, cloudUp: true,
			wantTgt: targetLocal,
		},
		{
			name: "RAG без чанков", q: routeQuery{message: "привет", ragOn: true, chunks: 0},
			enabled: true, mode: "auto", longCtx: 3000, cloudUp: true,
			wantTgt: targetLocal,
		},
		{
			name: "длинный контекст", q: routeQuery{message: "привет", messages: []api.Message{{Content: longMsg}}},
			enabled: true, mode: "auto", longCtx: 3000, cloudUp: true,
			wantTgt: targetCloud,
		},
		{
			name: "строгий JSON", q: routeQuery{message: "дай список", format: "jsonschema_structured"},
			enabled: true, mode: "auto", longCtx: 3000, cloudUp: true,
			wantTgt: targetCloud,
		},
		{
			name: "сложная задача", q: routeQuery{message: "проанализируй этот отчёт и сравни периоды"},
			enabled: true, mode: "auto", longCtx: 3000, cloudUp: true,
			wantTgt: targetCloud,
		},
		{
			name: "написать код", q: routeQuery{message: "напиши скрипт для бэкапа"},
			enabled: true, mode: "auto", longCtx: 3000, cloudUp: true,
			wantTgt: targetCloud,
		},
		{
			name: "простая задача", q: routeQuery{message: "что такое ретрай в тестах?"},
			enabled: true, mode: "auto", longCtx: 3000, cloudUp: true,
			wantTgt: targetLocal,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tgt, reason := routeTarget(tt.q, tt.enabled, tt.mode, tt.longCtx, tt.cloudUp)
			if tgt != tt.wantTgt {
				t.Fatalf("routeTarget = %q (%s), хочу %q", tgt, reason, tt.wantTgt)
			}
			switch tt.name {
			case "офлайн: прокси недоступен":
				if reason != reasonOffline {
					t.Fatalf("офлайн: reason = %q, хочу %q", reason, reasonOffline)
				}
			case "приватные данные RAG":
				if reason != reasonPrivateRAG {
					t.Fatalf("приватные данные: reason = %q, хочу %q", reason, reasonPrivateRAG)
				}
			}
		})
	}
}

// Приватные данные сильнее сложности: RAG-чанки найдены, вопрос сложный —
// маршрут остаётся локальным, чтобы контекст не покидал устройство.
func TestRouteTargetPrivateBeatsComplex(t *testing.T) {
	q := routeQuery{
		message: "проанализируй и сравни регламент",
		ragOn:   true, chunks: 2,
	}
	tgt, reason := routeTarget(q, true, "auto", 3000, true)
	if tgt != targetLocal || reason != reasonPrivateRAG {
		t.Fatalf("приватное должно бить сложное: got %q (%s)", tgt, reason)
	}
}

// estimateTokensMessages — грубая оценка: 4 символа = 1 токен.
func TestEstimateTokensMessages(t *testing.T) {
	msgs := []api.Message{{Content: strings.Repeat("x", 800)}}
	if got := estimateTokensMessages(msgs); got != 200 {
		t.Fatalf("estimateTokensMessages = %d, хочу 200", got)
	}
}

// Offline-интеграция: запрос чата при недоступном прокси должен уйти в
// локальную модель (cloud-клиент не используется). Проверяем через ручку
// статуса: offline=true при отсутствии прокси на ожидаемом адресе.
func TestRouterStatusOfflineWithNoProxy(t *testing.T) {
	cfg := config.Config{
		Router:        true,
		RouterMode:    "auto",
		CloudProxyURL: "http://127.0.0.1:1/v1", // гарантированно никого нет
		CloudToken:    "t",
		CloudModel:    "deepseek-flash",
	}
	s := New(api.New("http://localhost:0/v1", "", time.Second), cfg)
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/router/status", nil)
	s.handleRouterStatus(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, хочу 200", rec.Code)
	}
	body := rec.Body.String()
	if !strings.Contains(body, `"offline":true`) {
		t.Fatalf("ожидаю offline:true без прокси, получил: %s", body)
	}
	if !strings.Contains(body, `"enabled":true`) {
		t.Fatalf("ожидаю enabled:true, получил: %s", body)
	}
}

// Роутер выключен в конфиге: статус честно это отражает.
func TestRouterStatusDisabled(t *testing.T) {
	s := New(api.New("http://localhost:0/v1", "", time.Second), config.Config{Router: false})
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/router/status", nil)
	s.handleRouterStatus(rec, req)
	if !strings.Contains(rec.Body.String(), `"enabled":false`) {
		t.Fatalf("ожидаю enabled:false, получил: %s", rec.Body.String())
	}
}

// POST /api/router/mode с невалидным режимом — 400.
func TestHandleRouterModeInvalid(t *testing.T) {
	s := New(api.New("http://localhost:0/v1", "", time.Second), config.Config{})
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/api/router/mode",
		strings.NewReader(`{"mode":"hacker"}`))
	s.handleRouterMode(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("код = %d, хочу 400", rec.Code)
	}
}

// POST /api/router/mode переключает режим на лету (в т.ч. local_only).
func TestHandleRouterModeToggle(t *testing.T) {	cfg := config.Config{Router: true, RouterMode: "auto"}
	s := New(api.New("http://localhost:0/v1", "", time.Second), cfg)
	if s.routerMode() != "auto" {
		t.Fatalf("стартовый режим = %q, хочу auto", s.routerMode())
	}
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/api/router/mode",
		strings.NewReader(`{"mode":"local_only"}`))
	s.handleRouterMode(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("код = %d, хочу 200", rec.Code)
	}
	if s.routerMode() != "local_only" {
		t.Fatalf("режим после переключения = %q, хочу local_only", s.routerMode())
	}
	// local_only бьёт любые правила классификатора.
	tgt, _ := routeTarget(routeQuery{message: "проанализируй"}, true, s.routerMode(), 3000, true)
	if tgt != targetLocal {
		t.Fatalf("local_only: маршрут = %q, хочу local", tgt)
	}
}

// --- Интеграционные тесты пути эскалации (фейковые upstream-серверы) ---

// routerTestUpstream — OpenAI-совместимый фейк: стрим (chat) отдаёт чанк
// chatDelta, не-стрим (судья-JSON) — verdict. separateSSE — формат стрима.
func routerTestUpstream(t *testing.T, chatDelta, verdict string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Stream bool `json:"stream"`
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &req)
		if req.Stream {
			// Чат: SSE-стрим одним куском.
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", chatDelta)
			fmt.Fprint(w, "data: [DONE]\n\n")
			return
		}
		// Судья: не-стримовой chat completion с JSON-вердиктом.
		fmt.Fprintf(w, `{"choices":[{"message":{"role":"assistant","content":%q}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`, verdict)
	}))
}

// routerTestCloud — фейковое «облако» (прокси): /v1/health живой,
// /v1/chat/completions стримит чанк. Обращения считаются.
func routerTestCloud(t *testing.T, chatDelta string, hits *int32) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/health") {
			fmt.Fprint(w, `{"ok":true}`)
			return
		}
		atomic.AddInt32(hits, 1)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", chatDelta)
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
}

func newRouterServer(t *testing.T, localURL, cloudURL string) *httptest.Server {
	t.Helper()
	client := api.New(localURL, "test-key", 5*time.Second)
	cfg := config.Config{
		APIKey:        "test-key",
		BaseURL:       localURL,
		Model:         "test-model",
		Timeout:       5 * time.Second,
		Router:        true,
		RouterMode:    "auto",
		CloudProxyURL: cloudURL,
		CloudToken:    "tok",
		CloudModel:    "cloud-model",
		RouterLongCtx: 3000,
	}
	return httptest.NewServer(New(client, cfg).Handler())
}

// Эскалация: локальная модель отвечает ерундой, судья бракует ответ —
// запрос уходит в облако, пользователю показывается только облачный ответ.
func TestRouterEscalationOnJudgeFail(t *testing.T) {
	local := routerTestUpstream(t, "Столица Франции — Берлин", `{"correct": false, "comment": "фабрикация факта"}`)
	defer local.Close()
	var cloudHits int32
	cloud := routerTestCloud(t, "Столица Франции — Париж", &cloudHits)
	defer cloud.Close()
	ts := newRouterServer(t, local.URL, cloud.URL)

	resp, err := http.Post(ts.URL+"/api/chat", "application/json",
		strings.NewReader(`{"message":"Столица Франции?","maxRounds":6}`))
	if err != nil {
		t.Fatalf("POST /api/chat: %v", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if got := string(body); got != "Столица Франции — Париж" {
		t.Fatalf("ответ = %q, хочу облачный %q", got, "Столица Франции — Париж")
	}
	if atomic.LoadInt32(&cloudHits) == 0 {
		t.Fatal("облако не вызывалось — эскалация не сработала")
	}
	var last struct {
		Target    string `json:"target"`
		Final     string `json:"final"`
		Escalated bool   `json:"escalated"`
		Validated bool   `json:"validated"`
		Reason    string `json:"reason"`
		Model     string `json:"model"`
	}
	if err := json.NewDecoder(strings.NewReader(getBody(t, ts.URL+"/api/router/last"))).Decode(&last); err != nil {
		t.Fatalf("router/last: %v", err)
	}
	if last.Target != targetLocal || last.Final != targetCloud || !last.Escalated {
		t.Fatalf("маршрут: target=%s final=%s escalated=%v, хочу local→cloud c эскалацией", last.Target, last.Final, last.Escalated)
	}
	if last.Reason != reasonJudgeFail {
		t.Fatalf("reason = %q, хочу %q", last.Reason, reasonJudgeFail)
	}
	if last.Model != "cloud-model" {
		t.Fatalf("модель = %q, хочу cloud-model", last.Model)
	}
}

// Прямой маршрут: сложный вопрос уходит в облако без локальной попытки.
func TestRouterCloudDirectRoute(t *testing.T) {
	local := routerTestUpstream(t, "локальный ответ", `{"correct": true, "comment": "ок"}`)
	defer local.Close()
	var cloudHits int32
	cloud := routerTestCloud(t, "облачный ответ", &cloudHits)
	defer cloud.Close()
	ts := newRouterServer(t, local.URL, cloud.URL)

	resp, err := http.Post(ts.URL+"/api/chat", "application/json",
		strings.NewReader(`{"message":"Проанализируй этот отчёт и сравни периоды","maxRounds":6}`))
	if err != nil {
		t.Fatalf("POST /api/chat: %v", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if got := string(body); got != "облачный ответ" {
		t.Fatalf("ответ = %q, хочу %q", got, "облачный ответ")
	}
	var last struct {
		Target    string `json:"target"`
		Final     string `json:"final"`
		Escalated bool   `json:"escalated"`
		Reason    string `json:"reason"`
	}
	if err := json.NewDecoder(strings.NewReader(getBody(t, ts.URL+"/api/router/last"))).Decode(&last); err != nil {
		t.Fatalf("router/last: %v", err)
	}
	if last.Target != targetCloud || last.Final != targetCloud || last.Escalated {
		t.Fatalf("маршрут: target=%s final=%s escalated=%v, хочу cloud→cloud", last.Target, last.Final, last.Escalated)
	}
}

// Контрольные вопросы роутера зашиты в бинарник (go:embed) и отдаются по
// GET /api/router/queries — источник блоба «Проверка роутера» в UI и
// бенчмарка cmd/router-bench.
func TestRouterQueriesEndpoint(t *testing.T) {
	local := routerTestUpstream(t, "ок", `{"correct": true, "comment": "ок"}`)
	defer local.Close()
	ts := newRouterServer(t, local.URL, "http://127.0.0.1:1")
	var out struct {
		Queries []struct {
			ID    int    `json:"id"`
			Level string `json:"level"`
			Query string `json:"query"`
		} `json:"queries"`
	}
	if err := json.NewDecoder(strings.NewReader(getBody(t, ts.URL+"/api/router/queries"))).Decode(&out); err != nil {
		t.Fatalf("router/queries: %v", err)
	}
	if len(out.Queries) != 3 {
		t.Fatalf("вопросов = %d, хочу 3", len(out.Queries))
	}
	levels := map[string]bool{}
	for _, q := range out.Queries {
		if q.Query == "" {
			t.Fatalf("пустой вопрос в %+v", q)
		}
		levels[q.Level] = true
	}
	for _, want := range []string{"простой", "средний", "сложный"} {
		if !levels[want] {
			t.Fatalf("нет категории %q, получено %v", want, levels)
		}
	}
}

func getBody(t *testing.T, url string) string {
	t.Helper()
	resp, err := http.Get(url) //nolint:gosec // тестовый URL
	if err != nil {
		t.Fatalf("GET %s: %v", url, err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return string(b)
}

// Выбор облачной модели роутера из extra-провайдера: POST
// /api/router/cloud-model переключает модель на лету, прямой облачный
// маршрут (сложный вопрос) уходит к extra-провайдеру напрямую, а не на
// прокси deepseek (там allowlist ответил бы 403).
func TestRouterCloudModelExtraRoute(t *testing.T) {
	extra := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/models"):
			// Живая проверка доступности провайдера для cloudAvailable.
			fmt.Fprint(w, `{"data":[{"id":"gpu-model"}]}`)
		case strings.HasSuffix(r.URL.Path, "/chat/completions"):
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"облачный ответ extra\"}}]}\n\n")
			fmt.Fprint(w, "data: [DONE]\n\n")
		default:
			http.NotFound(w, r)
		}
	}))
	defer extra.Close()
	cloud := routerTestCloud(t, "ответ прокси (не должен использоваться)", new(int32))
	defer cloud.Close()

	client := api.New(cloud.URL, "test-key", 5*time.Second) // локальный фейк не нужен: маршрут сразу в облако
	cfg := config.Config{
		APIKey:        "test-key",
		BaseURL:       cloud.URL,
		Model:         "test-model",
		Timeout:       5 * time.Second,
		Router:        true,
		RouterMode:    "auto",
		CloudProxyURL: cloud.URL,
		CloudToken:    "tok",
		CloudModel:    "cloud-model",
		RouterLongCtx: 3000,
		ExtraBaseURL:  extra.URL,
		ExtraAPIKey:   "extra-key",
		ExtraModels:   []string{"gpu-model"},
	}
	ts := httptest.NewServer(New(client, cfg).Handler())

	// Неизвестная модель отклоняется.
	resp, err := http.Post(ts.URL+"/api/router/cloud-model", "application/json",
		strings.NewReader(`{"model":"qwen3:4b-instruct"}`))
	if err != nil {
		t.Fatalf("POST cloud-model: %v", err)
	}
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("код = %d, хочу 400 на локальную модель", resp.StatusCode)
	}
	resp.Body.Close()

	// Выбор extra-модели облачной роутера.
	resp, err = http.Post(ts.URL+"/api/router/cloud-model", "application/json",
		strings.NewReader(`{"model":"gpu-model"}`))
	if err != nil {
		t.Fatalf("POST cloud-model: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("код = %d, тело %q", resp.StatusCode, body)
	}
	if !strings.Contains(string(body), `"cloud_model":"gpu-model"`) {
		t.Fatalf("статус = %q, хочу cloud_model=gpu-model", body)
	}

	// Сложный вопрос: прямой облачный маршрут через extra-провайдера.
	resp, err = http.Post(ts.URL+"/api/chat", "application/json",
		strings.NewReader(`{"message":"Сравни архитектуры монолита и микросервисов.","maxRounds":6}`))
	if err != nil {
		t.Fatalf("POST /api/chat: %v", err)
	}
	body, _ = io.ReadAll(resp.Body)
	resp.Body.Close()
	if got := string(body); got != "облачный ответ extra" {
		t.Fatalf("ответ = %q, хочу %q", got, "облачный ответ extra")
	}
	var last struct {
		Target string `json:"target"`
		Final  string `json:"final"`
		Model  string `json:"model"`
	}
	if err := json.NewDecoder(strings.NewReader(getBody(t, ts.URL+"/api/router/last"))).Decode(&last); err != nil {
		t.Fatalf("router/last: %v", err)
	}
	if last.Target != targetCloud || last.Final != targetCloud || last.Model != "gpu-model" {
		t.Fatalf("маршрут: target=%s final=%s model=%s, хочу cloud→cloud модель gpu-model", last.Target, last.Final, last.Model)
	}
}

// Таймаут локальной модели: сторож не дождался первого токена — при доступном
// облаке запрос эскалирует в модель эскалации роутера, и пользователь получает
// облачный ответ, а не ошибку 504. Родительский ctx при эскалации не
// отменяется, поэтому повторный прогон в облаке возможен.
func TestRouterEscalationOnLocalTimeout(t *testing.T) {
	local := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Native-проверка Ollama для сторожа: модель числится загруженной —
		// отсрочка modelLoadGrace не срабатывает и сторож бьёт по расписанию.
		if r.Method == http.MethodGet && strings.HasSuffix(r.URL.Path, "/api/ps") {
			fmt.Fprint(w, `{"models":[{"name":"test-model"}]}`)
			return
		}
		var req struct {
			Stream bool `json:"stream"`
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &req)
		if req.Stream {
			time.Sleep(6 * time.Second) // дольше сторожевого таймаута (5 c)
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"поздний локальный ответ\"}}]}\n\n")
			fmt.Fprint(w, "data: [DONE]\n\n")
			return
		}
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"{\"correct\": true, \"comment\": \"ок\"}"}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
	}))
	defer local.Close()
	var cloudHits int32
	cloud := routerTestCloud(t, "облачный ответ после таймаута", &cloudHits)
	defer cloud.Close()

	// cfg.Timeout и таймаут клиента больше сторожевого (5 c из запроса):
	// родительский ctx и HTTP-клиент должны пережить сторожа, иначе
	// эскалация превратится в ошибку вместо переигровки в облаке.
	client := api.New(local.URL, "test-key", 30*time.Second)
	cfg := config.Config{
		APIKey:        "test-key",
		BaseURL:       local.URL,
		Model:         "test-model",
		Timeout:       30 * time.Second,
		Router:        true,
		RouterMode:    "auto",
		CloudProxyURL: cloud.URL,
		CloudToken:    "tok",
		CloudModel:    "cloud-model",
		RouterLongCtx: 3000,
	}
	ts := httptest.NewServer(New(client, cfg).Handler())

	resp, err := http.Post(ts.URL+"/api/chat", "application/json",
		strings.NewReader(`{"message":"Столица Франции?","maxRounds":6,"timeout":5}`))
	if err != nil {
		t.Fatalf("POST /api/chat: %v", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if got := string(body); got != "облачный ответ после таймаута" {
		t.Fatalf("ответ = %q, хочу облачный %q (эскалация по таймауту)", got, "облачный ответ после таймаута")
	}
	if atomic.LoadInt32(&cloudHits) == 0 {
		t.Fatal("облако не вызывалось — таймаут-эскалация не сработала")
	}
	var last struct {
		Target    string `json:"target"`
		Final     string `json:"final"`
		Escalated bool   `json:"escalated"`
		Reason    string `json:"reason"`
		Model     string `json:"model"`
	}
	if err := json.NewDecoder(strings.NewReader(getBody(t, ts.URL+"/api/router/last"))).Decode(&last); err != nil {
		t.Fatalf("router/last: %v", err)
	}
	if last.Target != targetLocal || last.Final != targetCloud || !last.Escalated {
		t.Fatalf("маршрут: target=%s final=%s escalated=%v, хочу local→cloud c эскалацией", last.Target, last.Final, last.Escalated)
	}
	if last.Reason != reasonTimeout {
		t.Fatalf("reason = %q, хочу %q", last.Reason, reasonTimeout)
	}
	if last.Model != "cloud-model" {
		t.Fatalf("модель = %q, хочу cloud-model", last.Model)
	}
}
