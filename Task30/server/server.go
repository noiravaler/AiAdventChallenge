// Package server serves the browser chat interface.
package server

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
	"ai-chat-go/indexer"
	"ai-chat-go/mcpboot"
	"ai-chat-go/mcpclient"
	"ai-chat-go/scheduler"
	"ai-chat-go/tools"
)

//go:embed static/index.html
var indexHTML []byte

// defaultNoReplyTimeout aborts the request when the model produces no token
// (visible content or reasoning trace) for this long. It can be overridden per
// request by the "timeout" field (5..30 s) from the UI slider.
const defaultNoReplyTimeout = 10 * time.Second

// modelRefreshTimeout caps how long /api/models spends querying the upstream
// /models endpoint before falling back to the last known model list.
const modelRefreshTimeout = 5 * time.Second

// modelLoadGrace — добавка к сторожевому таймеру «первого токена», когда
// модель ещё не загружена в память (холодный старт): загрузка весов занимает
// секунды, и без добавки она выглядела бы как молчание модели.
const modelLoadGrace = 60 * time.Second

// Server keeps the conversation state for the browser chat.
type Server struct {
	client *api.Client
	cfg    config.Config

	// genCh — слот генерации (ёмкость 1): второй одновременный запрос чата
	// отклоняется сразу с 409, вместо молчаливого ожидания в очереди.
	genCh chan struct{}
	mu    sync.Mutex // guards history and model selection
	hist  []api.Message

	scenarioDir string // каталог сохранённых сценариев истории чата (cfg.ScenarioDir)

	model          string        // currently selected model
	models         []string      // models offered in the contact sidebar
	embedModel     string        // выбранная модель эмбеддингов (индекс/RAG)
	rerankModel    string        // выбранная модель реранкера (вторая ступень поиска)
	noReplyTimeout time.Duration // abort when the model stays silent this long

	reserve      *api.Client // independent fallback provider (not via GPUStack)
	reserveModel string      // model served by the reserve provider

	// cloud — облачный клиент Task30 через СВОЙ прокси (cmd/router-proxy):
	// ключ облака не в клиентском приложении, наружу уходит только токен
	// прокси. nil, если роутер выключен или прокси не задан.
	cloud      *api.Client
	cloudModel string

	// router — состояние двухмодельного роутера (server/router.go).
	router routerState

	// Extra — второй показываемый провайдер (Task26: GPUStack рядом с
	// локальной Ollama). Его модели попадают в общий список сайдбара; выбор
	// такой модели переключает endpoint для чата (modelRoute).
	extra       *api.Client
	extraModels []string
	extraLabel  string

	// modelRoute сопоставляет имя модели с её клиентом (extra, reserve),
	// отсутствие записи = основной клиент. Защищено routeMu: читается на
	// каждом запросе чата, перестраивается в refreshModels.
	routeMu    sync.RWMutex
	modelRoute map[string]*api.Client

	lastDetail string // compact JSON of the last error/limit detail (Детали panel)
	lastRag    string // compact JSON of the last RAG search info (Детали panel)

	// lastTrace keeps the last chat run's interaction steps and aggregated
	// token accounting / duration, served to the "Детали" panel.
	lastSteps      []tools.RunStep
	lastTokens     int
	lastPrompt     int
	lastCompletion int
	lastTimeMS     int64

	// Тумблер «локальная модель» (server/ollamactl.go): ollamaStart — способ
	// поднять сервер, ollamaStop — способ его остановить (тумблер ВЫКЛ);
	// оба передаются из app (ensureOllama / stopOllama). nil-стоп — тумблер
	// ограничивается выгрузкой модели из памяти.
	ollamaStart func(ctx context.Context) error
	ollamaStop  func()

	// curGenCancel отменяет текущую генерацию (тумблер ВЫКЛ = «падение
	// модели» в процессе ответа). Защищено curGenMu; генерация одна —
	// слот genCh, поэтому очистка выполняется без сравнения функций.
	curGenMu     sync.Mutex
	curGenCancel context.CancelCauseFunc
}

// Option настраивает Server в New (вариативные опции не ломают
// существующие вызовы New(client, cfg) в тестах).
type Option func(*Server)

// WithOllamaControl передаёт серверу способы поднять и остановить локальный
// Ollama (app/ollama.go → ensureOllama / stopOllama): тумблер «локальная
// модель» поднимает сервер при включении и останавливает процесс при
// выключении.
func WithOllamaControl(start func(ctx context.Context) error, stop func()) Option {
	return func(s *Server) { s.ollamaStart, s.ollamaStop = start, stop }
}

// New creates a web chat server with the system prompt from cfg.
func New(client *api.Client, cfg config.Config, opts ...Option) *Server {
	s := &Server{
		client:         client,
		cfg:            cfg,
		genCh:          make(chan struct{}, 1),
		noReplyTimeout: defaultNoReplyTimeout,
	}
	s.models = append([]string(nil), cfg.Models...)
	if len(s.models) == 0 {
		s.models = append([]string(nil), config.DefaultModels...)
	}
	s.model = cfg.Model
	if s.model == "" && len(s.models) > 0 {
		s.model = s.models[0]
	}
	s.embedModel = cfg.EmbedModel
	if s.embedModel == "" {
		s.embedModel = config.DefaultEmbedModel
	}
	s.rerankModel = cfg.RerankModel
	if s.rerankModel == "" {
		s.rerankModel = config.DefaultRerankModel
	}
	// Independent reserve provider: not related to the main endpoint at all.
	if cfg.ReserveBaseURL != "" {
		s.reserve = api.New(cfg.ReserveBaseURL, cfg.ReserveAPIKey, cfg.Timeout)
		s.reserve.DebugLog = nil // панель «Детали» читает обмены из памяти клиента
		s.reserve.Temperature = cfg.Temperature
		s.reserveModel = cfg.ReserveModel
	}
	// Task30: облачный клиент роутера — через свой прокси (ключ облака не
	// в клиентском приложении). Прокси говорит на OpenAI /v1, поэтому
	// обычного api.Client достаточно; наружу уходит только токен прокси.
	if cfg.Router && cfg.CloudProxyURL != "" {
		s.cloud = api.New(cfg.CloudProxyURL, cfg.CloudToken, cfg.Timeout)
		s.cloud.DebugLog = nil
		s.cloud.Temperature = cfg.Temperature
		s.cloudModel = cfg.CloudModel
	}
	s.router.mode = cfg.RouterMode
	if s.router.mode == "" {
		s.router.mode = "auto"
	}
	// Extra provider (GPUStack рядом с локальной Ollama): список моделей
	// обновляется в refreshModels, seed — AI_EXTRA_MODELS.
	s.extraLabel = cfg.ExtraLabel
	if s.extraLabel == "" {
		s.extraLabel = "gpustack"
	}
	if cfg.ExtraBaseURL != "" {
		s.extra = api.New(cfg.ExtraBaseURL, cfg.ExtraAPIKey, cfg.Timeout)
		s.extra.DebugLog = nil
		s.extra.Temperature = cfg.Temperature
		s.extraModels = append([]string(nil), cfg.ExtraModels...)
	}
	s.modelRoute = make(map[string]*api.Client)
	s.rebuildRoutes()
	s.hist = make([]api.Message, 0, 16)
	if cfg.System != "" {
		s.hist = append(s.hist, api.SystemMessage(cfg.System))
	}
	s.scenarioDir = cfg.ScenarioDir
	if s.scenarioDir == "" {
		s.scenarioDir = "scenarios"
	}
	// Инструмент benchmark_model: движок бенчмарка живёт в этом пакете, поэтому
	// подписка ставится при создании сервера (в CLI-режиме сервер не создаётся
	// и инструмент остаётся скрытым от модели).
	tools.SetBenchRun(s.RunBenchTool)
	for _, opt := range opts {
		if opt != nil {
			opt(s)
		}
	}
	return s
}

// isReserve reports whether the model belongs to the reserve provider.
func (s *Server) isReserve(model string) bool {
	return s.reserveModel != "" && model == s.reserveModel
}

// rebuildRoutes re-maps model name → client (extra, reserve). Основной клиент
// в карту не пишется: отсутствие записи означает главный endpoint. Имена из
// главного списка имеют приоритет над extra при коллизии.
func (s *Server) rebuildRoutes() {
	route := make(map[string]*api.Client)
	if s.reserve != nil && s.reserveModel != "" {
		route[s.reserveModel] = s.reserve
	}
	if s.extra != nil {
		for _, m := range s.extraModels {
			if _, taken := route[m]; !taken {
				route[m] = s.extra
			}
		}
	}
	s.routeMu.Lock()
	s.modelRoute = route
	s.routeMu.Unlock()
}

// isExtra reports whether the model is served by the extra provider.
func (s *Server) isExtra(model string) bool {
	s.routeMu.RLock()
	defer s.routeMu.RUnlock()
	c, ok := s.modelRoute[model]
	return ok && c == s.extra
}

// clientFor returns the API client responsible for the given model: the
// extra client for GPUStack models, the reserve client for the reserve model,
// the main client otherwise.
func (s *Server) clientFor(model string) *api.Client {
	// Модель облака роутера обслуживается облачным клиентом. Исключение —
	// выбранная облачная модель extra-провайдера (например, GPUStack): она
	// ходит напрямую в своего провайдера через modelRoute, а не через
	// прокси deepseek (иначе прокси ответит 403 — модели нет в allowlist).
	if s.cloud != nil && model != "" && model == s.currentCloudModel() && !s.isExtra(model) {
		return s.cloud
	}
	s.routeMu.RLock()
	defer s.routeMu.RUnlock()
	if c, ok := s.modelRoute[model]; ok {
		return c
	}
	return s.client
}

// clientStream streams a chat completion through the client responsible for
// the given model (main provider or the reserve one). onActivity fires for
// every model token, including reasoning chunks not shown in the chat.
func (s *Server) clientStream(ctx context.Context, model string, messages []api.Message, maxTokens int, onDelta func(string), onActivity func(), opts ...api.Option) (string, error) {
	return s.clientFor(model).StreamChatWithActivity(ctx, model, messages, maxTokens, onDelta, onActivity, opts...)
}

// refreshModels queries the upstream /models endpoint, drops obviously non-chat
// models and updates the sidebar list. On any error — or when nothing chat-like
// is left — the currently known list is kept untouched. Список extra-провайдера
// (GPUStack) обновляется независимо: его недоступность не ломает основной.
func (s *Server) refreshModels(ctx context.Context) {
	ids, err := s.client.ListModels(ctx)
	if err != nil {
		return
	}
	chat := filterChatModels(ids)
	if len(chat) == 0 {
		return
	}
	// Reserve-модель обслуживается другим провайдером, но должна оставаться
	// видимой и выбираемой в списке моделей.
	if s.reserveModel != "" {
		known := false
		for _, m := range chat {
			if m == s.reserveModel {
				known = true
				break
			}
		}
		if !known {
			chat = append(chat, s.reserveModel)
		}
	}

	s.mu.Lock()
	s.models = chat
	// Keep a valid current selection after the list is replaced.
	found := false
	for _, m := range s.models {
		if m == s.model {
			found = true
			break
		}
	}
	if !found {
		for _, m := range s.extraModels {
			if m == s.model {
				found = true
				break
			}
		}
	}
	// Модель reserve-провайдера главный endpoint не отдаёт в /models —
	// отсутствие в списке не повод переключаться: она обслуживается иначе
	// (например, облачная модель при локальном основном endpoint).
	if !found && s.isReserve(s.model) {
		found = true
	}
	if !found {
		s.model = s.models[0]
	}
	s.mu.Unlock()

	// Extra-список: только при живом endpoint; иначе остаётся прежний
	// (seed из AI_EXTRA_MODELS), чтобы модели не пропадали из сайдбара.
	if s.extra != nil {
		if eids, err := s.extra.ListModels(ctx); err == nil {
			if echat := filterChatModels(eids); len(echat) > 0 {
				s.mu.Lock()
				s.extraModels = echat
				s.mu.Unlock()
			}
		}
	}
	s.rebuildRoutes()
}

// filterChatModels removes model IDs that are clearly not chat completions:
// embeddings, rerankers and speech/audio models, matched by name patterns.
func filterChatModels(ids []string) []string {
	out := make([]string, 0, len(ids))
	for _, id := range ids {
		lower := strings.ToLower(id)
		if strings.Contains(lower, "embedding") ||
			strings.Contains(lower, "bge-") ||
			strings.Contains(lower, "bge_") ||
			strings.Contains(lower, "rerank") ||
			strings.Contains(lower, "whisper") ||
			strings.Contains(lower, "tts") ||
			strings.Contains(lower, "audio") ||
			strings.Contains(lower, "asr") {
			continue
		}
		out = append(out, id)
	}
	return out
}

// Handler returns the HTTP routes of the web chat.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", s.handleIndex)
	mux.HandleFunc("GET /api/info", s.handleInfo)
	mux.HandleFunc("GET /api/models", s.handleModels)
	mux.HandleFunc("GET /api/history", s.handleHistory)
	mux.HandleFunc("POST /api/chat", s.handleChat)
	mux.HandleFunc("GET /api/model-status", s.handleModelStatus)
	mux.HandleFunc("POST /api/local-model", s.handleLocalModel)
	mux.HandleFunc("POST /api/model", s.handleModel)
	mux.HandleFunc("GET /api/embed-models", s.handleEmbedModels)
	mux.HandleFunc("POST /api/embed-models", s.handleEmbedModels)
	mux.HandleFunc("POST /api/reset", s.handleReset)
	mux.HandleFunc("GET /api/debug", s.handleDebug)
	mux.HandleFunc("GET /api/bench", s.handleBench)
	mux.HandleFunc("POST /api/bench", s.handleBench)

	// Раздача изображений, сохранённых из результатов MCP-инструментов
	// (например, SVG-карт chart_render), для показа в сообщениях чата.
	mux.HandleFunc("GET /files/{name}", s.handleFile)
	mux.HandleFunc("GET /api/mcp", s.handleMCP)
	mux.HandleFunc("POST /api/mcp/reconnect", s.handleMCPReconnect)
	mux.HandleFunc("POST /api/mcp/toggle", s.handleMCPToggle)
	mux.HandleFunc("POST /api/mcp/stop", s.handleMCPStop)
	mux.HandleFunc("POST /api/mcp/start", s.handleMCPStart)

	// Планировщик фоновых задач: список, CRUD, ручной запуск, результаты.
	mux.HandleFunc("GET /api/scheduler", s.handleScheduler)
	mux.HandleFunc("POST /api/scheduler/add", s.handleSchedulerAdd)
	mux.HandleFunc("POST /api/scheduler/update", s.handleSchedulerUpdate)
	mux.HandleFunc("POST /api/scheduler/remove", s.handleSchedulerRemove)
	mux.HandleFunc("POST /api/scheduler/toggle", s.handleSchedulerToggle)
	mux.HandleFunc("POST /api/scheduler/run", s.handleSchedulerRun)
	mux.HandleFunc("GET /api/scheduler/results", s.handleSchedulerResults)

	// Пайплайн индексации (пакет indexer): сборка индекса, статус, поиск.
	mux.HandleFunc("POST /api/index", s.handleIndexBuild)
	mux.HandleFunc("GET /api/index/status", s.handleIndexStatus)
	mux.HandleFunc("POST /api/search", s.handleIndexSearch)
	mux.HandleFunc("POST /api/search/compare", s.handleIndexSearchCompare)

	// Контрольные вопросы по docs/ с проверкой ожидаемых ответов.
	mux.HandleFunc("GET /api/quiz", s.handleQuiz)
	mux.HandleFunc("POST /api/validate", s.handleValidate)
	mux.HandleFunc("GET /api/dialog", s.handleDialog)
	mux.HandleFunc("GET /api/scenarios", s.handleScenarioList)
	mux.HandleFunc("POST /api/scenarios", s.handleScenarioSave)
	mux.HandleFunc("POST /api/scenarios/run", s.handleScenarioRun)
	mux.HandleFunc("DELETE /api/scenarios", s.handleScenarioDelete)

	// Task30: двухмодельный роутер — статус для бейджа UI, итог
	// последней маршрутизации, переключение режима и выбор облачной
	// модели на лету.
	mux.HandleFunc("GET /api/router/status", s.handleRouterStatus)
	mux.HandleFunc("GET /api/router/last", s.handleRouterLast)
	mux.HandleFunc("GET /api/router/queries", s.handleRouterQueries)
	mux.HandleFunc("POST /api/router/cloud-model", s.handleRouterCloudModel)
	mux.HandleFunc("POST /api/router/mode", s.handleRouterMode)
	return mux
}

// mcpServerView is a ServerInfo enriched with process-control fields for the
// UI: whether the chat can raise/stop the server itself and whether the
// process is currently spawned by the chat.
type mcpServerView struct {
	mcpclient.ServerInfo
	Local   bool `json:"local"`   // локальный сервер: доступны кнопки «стоп»/«поднять»
	Process bool `json:"process"` // процесс поднят самим чатом (mcpboot)
}

// handleMCP returns the per-server MCP connection status and tool lists for
// the sidebar badge and the "Инструменты MCP" menu.
func (s *Server) handleMCP(w http.ResponseWriter, r *http.Request) {
	if hub := mcpclient.Default(); hub != nil {
		infos := hub.Infos()
		out := make([]mcpServerView, 0, len(infos))
		for _, in := range infos {
			out = append(out, mcpServerView{
				ServerInfo: in,
				Local:      mcpboot.Bootable(in.Slug),
				Process:    mcpboot.IsRunning(in.Slug),
			})
		}
		writeJSON(w, map[string]any{"servers": out})
		return
	}
	writeJSON(w, map[string]any{"servers": []any{}})
}

// handleMCPReconnect forces a fresh connection: to one server (JSON body
// {"slug": "..."}) or to all of them when the slug is empty. Responds with
// the refreshed per-server status.
func (s *Server) handleMCPReconnect(w http.ResponseWriter, r *http.Request) {
	hub := mcpclient.Default()
	if hub == nil {
		writeJSON(w, map[string]any{"servers": []any{}, "error": "MCP не настроен: задайте AI_MCP_URLS"})
		return
	}
	var req struct {
		Slug string `json:"slug"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<10)).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	req.Slug = strings.TrimSpace(req.Slug)
	if req.Slug == "" {
		_ = hub.DialAll(r.Context())
	} else {
		_ = hub.Dial(r.Context(), req.Slug)
	}
	writeJSON(w, map[string]any{"servers": hub.Infos()})
}

// handleMCPToggle switches one MCP server on or off (the sidebar toggle):
// JSON body {"slug": "dubai", "enabled": false}. A disabled server is
// disconnected and its tools are not passed to the model; enabling dials it
// again. Responds with the refreshed per-server status.
func (s *Server) handleMCPToggle(w http.ResponseWriter, r *http.Request) {
	hub := mcpclient.Default()
	if hub == nil {
		writeJSON(w, map[string]any{"servers": []any{}, "error": "MCP не настроен: задайте AI_MCP_URLS"})
		return
	}
	var req struct {
		Slug    string `json:"slug"`
		Enabled *bool  `json:"enabled"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<10)).Decode(&req); err != nil ||
		req.Enabled == nil || strings.TrimSpace(req.Slug) == "" {
		http.Error(w, "invalid request body: нужен {\"slug\": \"...\", \"enabled\": true|false}", http.StatusBadRequest)
		return
	}
	_ = hub.SetEnabled(r.Context(), strings.TrimSpace(req.Slug), *req.Enabled)
	writeJSON(w, map[string]any{"servers": hub.Infos()})
}

// mcpServerDef returns the configured definition of the given slug (nil if the
// slug is not in the server list).
func (s *Server) mcpServerDef(slug string) *config.MCPServer {
	for _, srv := range s.cfg.MCPServers {
		if strings.EqualFold(srv.Slug, slug) {
			srv := srv
			return &srv
		}
	}
	return nil
}

// mcpBootOptions maps the config onto mcpboot per-slug options.
func (s *Server) mcpBootOptions() mcpboot.Options {
	return mcpboot.Options{
		Dir:       s.cfg.MCPDir,
		Bin:       s.cfg.MCPBin,
		Timeout:   s.cfg.MCPStartTimeout,
		LogFile:   s.cfg.MCPLog,
		AffirmDir: s.cfg.MCPAffirmDir,
		AffirmBin: s.cfg.MCPAffirmBin,
		AffirmLog: s.cfg.MCPAffirmLog,
	}
}

// handleMCPStop "роняет" локальный MCP-сервер кнопкой — симуляция отказа
// сервиса (JSON body {"slug": "orbit"}). Процесс останавливается (если он был
// поднят чатом), сессия закрывается, но инструменты сервера остаются в списке,
// передаваемом модели: модель видит инструменты и получает ошибку при вызове.
// Это независимая кнопка, в отличие от тумблера, убирающего инструменты.
func (s *Server) handleMCPStop(w http.ResponseWriter, r *http.Request) {
	hub := mcpclient.Default()
	if hub == nil {
		writeJSON(w, map[string]any{"servers": []any{}, "error": "MCP не настроен: задайте AI_MCP_URLS"})
		return
	}
	var req struct {
		Slug string `json:"slug"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<10)).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	slug := strings.TrimSpace(req.Slug)
	if slug == "" {
		http.Error(w, "invalid request body: нужен {\"slug\": \"...\"}", http.StatusBadRequest)
		return
	}
	note := "процесс не был поднят чатом — остановлено соединение"
	if mcpboot.StopSlug(slug) {
		note = "процесс остановлен"
	}
	if err := hub.Stop(slug); err != nil {
		writeJSON(w, map[string]any{"servers": hub.Infos(), "error": err.Error()})
		return
	}
	writeJSON(w, map[string]any{"servers": hub.Infos(), "note": note})
}

// handleMCPStart поднимает остановленный кнопкой сервер (JSON body
// {"slug": "orbit"}): снимает флаг «остановлен», при необходимости запускает
// локальный процесс заново (mcpboot) и подключается. Responds with the
// refreshed per-server status.
func (s *Server) handleMCPStart(w http.ResponseWriter, r *http.Request) {
	hub := mcpclient.Default()
	if hub == nil {
		writeJSON(w, map[string]any{"servers": []any{}, "error": "MCP не настроен: задайте AI_MCP_URLS"})
		return
	}
	var req struct {
		Slug string `json:"slug"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<10)).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	slug := strings.TrimSpace(req.Slug)
	if slug == "" {
		http.Error(w, "invalid request body: нужен {\"slug\": \"...\"}", http.StatusBadRequest)
		return
	}
	if err := hub.Resume(slug); err != nil {
		writeJSON(w, map[string]any{"servers": hub.Infos(), "error": err.Error()})
		return
	}
	var notes []string
	if def := s.mcpServerDef(slug); def != nil && mcpboot.Bootable(slug) {
		notes = append(notes, mcpboot.EnsureSlug(r.Context(), *def, s.mcpBootOptions())...)
	}
	if err := hub.Dial(r.Context(), slug); err != nil {
		notes = append(notes, err.Error())
	}
	writeJSON(w, map[string]any{"servers": hub.Infos(), "note": strings.Join(notes, "; ")})
}

// ------------------------------------------------------------ планировщик

// schedDisabledBody is the JSON answer when the scheduler is off.
const schedDisabledBody = "Планировщик выключен (флаг -scheduler / AI_SCHEDULER=0)"

// handleScheduler returns the job list for the sidebar "Планировщик" block.
func (s *Server) handleScheduler(w http.ResponseWriter, r *http.Request) {
	if sched := scheduler.Default(); sched != nil {
		writeJSON(w, map[string]any{"jobs": sched.List()})
		return
	}
	writeJSON(w, map[string]any{"jobs": []any{}})
}

// handleSchedulerAdd creates a job from JSON body {name, prompt, schedule,
// system?, tz?, model?, enabled}. Responds with the refreshed job list.
func (s *Server) handleSchedulerAdd(w http.ResponseWriter, r *http.Request) {
	sched := scheduler.Default()
	if sched == nil {
		http.Error(w, schedDisabledBody, http.StatusServiceUnavailable)
		return
	}
	var req scheduler.Job
	if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&req); err != nil {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	if _, err := sched.Add(req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	writeJSON(w, map[string]any{"jobs": sched.List()})
}

// handleSchedulerUpdate replaces the configuration of one job.
func (s *Server) handleSchedulerUpdate(w http.ResponseWriter, r *http.Request) {
	sched := scheduler.Default()
	if sched == nil {
		http.Error(w, schedDisabledBody, http.StatusServiceUnavailable)
		return
	}
	var req scheduler.Job
	if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&req); err != nil {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	if _, err := sched.Update(req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	writeJSON(w, map[string]any{"jobs": sched.List()})
}

// handleSchedulerRemove deletes one job by id.
func (s *Server) handleSchedulerRemove(w http.ResponseWriter, r *http.Request) {
	sched := scheduler.Default()
	if sched == nil {
		http.Error(w, schedDisabledBody, http.StatusServiceUnavailable)
		return
	}
	var req struct {
		ID string `json:"id"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<10)).Decode(&req); err != nil || strings.TrimSpace(req.ID) == "" {
		http.Error(w, "invalid request body: нужен {\"id\": \"...\"}", http.StatusBadRequest)
		return
	}
	if err := sched.Remove(strings.TrimSpace(req.ID)); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	writeJSON(w, map[string]any{"jobs": sched.List()})
}

// handleSchedulerToggle switches one job on or off.
func (s *Server) handleSchedulerToggle(w http.ResponseWriter, r *http.Request) {
	sched := scheduler.Default()
	if sched == nil {
		http.Error(w, schedDisabledBody, http.StatusServiceUnavailable)
		return
	}
	var req struct {
		ID      string `json:"id"`
		Enabled *bool  `json:"enabled"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<10)).Decode(&req); err != nil ||
		req.Enabled == nil || strings.TrimSpace(req.ID) == "" {
		http.Error(w, "invalid request body: нужен {\"id\": \"...\", \"enabled\": true|false}", http.StatusBadRequest)
		return
	}
	if _, err := sched.Toggle(strings.TrimSpace(req.ID), *req.Enabled); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	writeJSON(w, map[string]any{"jobs": sched.List()})
}

// handleSchedulerRun starts a job right now (asynchronously).
func (s *Server) handleSchedulerRun(w http.ResponseWriter, r *http.Request) {
	sched := scheduler.Default()
	if sched == nil {
		http.Error(w, schedDisabledBody, http.StatusServiceUnavailable)
		return
	}
	var req struct {
		ID string `json:"id"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<10)).Decode(&req); err != nil || strings.TrimSpace(req.ID) == "" {
		http.Error(w, "invalid request body: нужен {\"id\": \"...\"}", http.StatusBadRequest)
		return
	}
	if err := sched.RunNow(strings.TrimSpace(req.ID)); err != nil {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	writeJSON(w, map[string]any{"jobs": sched.List()})
}

// handleSchedulerResults returns the result ring of one job (?id=...).
func (s *Server) handleSchedulerResults(w http.ResponseWriter, r *http.Request) {
	sched := scheduler.Default()
	if sched == nil {
		http.Error(w, schedDisabledBody, http.StatusServiceUnavailable)
		return
	}
	id := strings.TrimSpace(r.URL.Query().Get("id"))
	res := sched.Results(id)
	if res == nil {
		res = []scheduler.Result{}
	}
	writeJSON(w, map[string]any{"results": res})
}

func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = w.Write(indexHTML)
}

func (s *Server) handleInfo(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, map[string]any{
		"model":           s.currentModel(),
		"default_model":   s.cfg.Model,
		"baseURL":         s.cfg.BaseURL,
		"max_tokens":      s.defaultMaxTokens(),
		"rag":             s.cfg.Rag,            // начальное состояние тумблера RAG в UI
		"rerank":          s.cfg.Rerank,         // начальное состояние тумблера реранкера
		"rewrite":         s.cfg.Rewrite,        // начальное состояние тумблера переформулировки
		"rewrite_history": s.cfg.RewriteHistory, // начальное значение ползунка «реплик для поиска»
	})
}

// defaultMaxTokens is the max_tokens value offered to the client before a user
// changes it with the slider, clamped to the 1..15000 UI range.
func (s *Server) defaultMaxTokens() int {
	v := s.cfg.MaxTokens
	if v <= 0 {
		v = 15000
	}
	if v > 15000 {
		v = 15000
	}
	return v
}

// clampRounds keeps the tool-call round budget within the 1..10 range used by
// the UI slider; a non-positive value yields the default of 6 rounds.
func clampRounds(v int) int {
	switch {
	case v <= 0:
		return 6
	case v < 1:
		return 1
	case v > 10:
		return 10
	default:
		return v
	}
}

// normalizeFormat maps the browser's format selector to a value the API client
// understands: "json" requests a JSON object, "jsonschema" and
// "jsonschema_structured" request a JSON Schema, anything else plain text.
func normalizeFormat(f string) string {
	switch strings.ToLower(strings.TrimSpace(f)) {
	case "json":
		return "json"
	case "jsonschema", "json_schema":
		return "jsonschema"
	case "jsonschema_structured", "structured":
		return "jsonschema_structured"
	default:
		return "text"
	}
}

// currentModel returns the currently selected model.
func (s *Server) currentModel() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.model
}

// currentEmbedModel returns the embedding model selected in settings.
func (s *Server) currentEmbedModel() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.embedModel
}

// currentRerankModel returns the reranker model selected in settings
// (second search stage; served by the main endpoint's /v1/rerank).
func (s *Server) currentRerankModel() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.rerankModel
}

// isReservedEmbed reports whether the model is one of the external (Polza)
// embedding alternatives.
func isReservedEmbed(model string) bool {
	for _, m := range config.DefaultReservedEmbedModels {
		if m == model {
			return true
		}
	}
	return false
}

// embedderFor builds an embeddings client for the given model. Reserved models
// live on the Polza endpoint (the main GPUStack endpoint does not serve them);
// everything else uses the main or AI_EMBED_BASE_URL endpoint.
func (s *Server) embedderFor(model string) *indexer.Embedder {
	base, key := s.cfg.BaseURL, s.cfg.APIKey
	if s.cfg.EmbedBaseURL != "" {
		base = s.cfg.EmbedBaseURL
	}
	if isReservedEmbed(model) {
		base, key = s.cfg.PolzaBaseURL, s.cfg.PolzaAPIKey
	}
	if base == "" {
		base = s.cfg.BaseURL
	}
	return indexer.NewEmbedder(base, key, model, s.cfg.Timeout).WithBatch(s.cfg.EmbedBatch)
}

// embedder is the client for the currently selected embedding model.
func (s *Server) embedder() *indexer.Embedder {
	return s.embedderFor(s.currentEmbedModel())
}

// embedEndpoint reports the base URL the currently selected embedding model is
// served from (для панели «Детали»: локальный Ollama, Polza или внешний
// endpoint эмбеддингов).
func (s *Server) embedEndpoint() string {
	if isReservedEmbed(s.currentEmbedModel()) {
		return s.cfg.PolzaBaseURL
	}
	if s.cfg.EmbedBaseURL != "" {
		return s.cfg.EmbedBaseURL
	}
	return s.cfg.BaseURL
}

// modelInfo is one row of the sidebar model list: id plus provider label
// ("local" — основной endpoint, локальная Ollama в Task26; иначе — подпись
// extra-провайдера, по умолчанию "gpustack").
type modelInfo struct {
	ID     string `json:"id"`
	Source string `json:"source"`
}

// handleModels lists the models available in the contact sidebar, refreshing
// them from the upstream /models endpoint so the sidebar always shows current
// chat models. When the refresh fails the last known list is used (seeded from
// AI_MODELS / DefaultModels). Локальные и extra-модели (GPUStack) идут общим
// списком с меткой источника; резервная модель передаётся отдельно —
// фронтенд рисует её в самом низу списка.
func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), modelRefreshTimeout)
	s.refreshModels(ctx)
	cancel()

	s.mu.Lock()
	local := append([]string(nil), s.models...)
	extra := append([]string(nil), s.extraModels...)
	label := s.extraLabel
	current := s.model
	s.mu.Unlock()

	infos := make([]modelInfo, 0, len(local)+len(extra))
	for _, m := range local {
		infos = append(infos, modelInfo{ID: m, Source: "local"})
	}
	for _, m := range extra {
		infos = append(infos, modelInfo{ID: m, Source: label})
	}
	out := map[string]any{"models": infos, "current": current}
	if s.reserveModel != "" {
		out["reserve"] = s.reserveModel
		out["reserve_ready"] = s.cfg.ReserveConfigured()
	}
	writeJSON(w, out)
}

// handleModel switches the active model and opens a fresh session.
func (s *Server) handleModel(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Model string `json:"model"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	req.Model = strings.TrimSpace(req.Model)
	if req.Model == "" {
		http.Error(w, "model is empty", http.StatusBadRequest)
		return
	}

	// Первая проверка без обновления списков (обычный быстрый путь).
	valid := false
	s.mu.Lock()
	for _, m := range s.models {
		if m == req.Model {
			valid = true
			break
		}
	}
	if !valid && s.isExtra(req.Model) {
		valid = true
	}
	s.mu.Unlock()

	// Extra-модель могла появиться в ещё не обновлённом списке GPUStack:
	// обновляем оба списка и проверяем снова.
	if !valid && s.extra != nil && !s.isReserve(req.Model) {
		rctx, cancel := context.WithTimeout(r.Context(), modelRefreshTimeout)
		s.refreshModels(rctx)
		cancel()
		s.mu.Lock()
		for _, m := range s.models {
			if m == req.Model {
				valid = true
				break
			}
		}
		if !valid && s.isExtra(req.Model) {
			valid = true
		}
		s.mu.Unlock()
	}

	if !valid && s.isReserve(req.Model) {
		if !s.cfg.ReserveConfigured() {
			http.Error(w, "Резервный провайдер не настроен: задайте AI_RESERVE_API_KEY (и, при необходимости, AI_RESERVE_BASE_URL/AI_RESERVE_MODEL) в .env", http.StatusServiceUnavailable)
			return
		}
		valid = true
	}
	if !valid {
		http.Error(w, "unknown model", http.StatusBadRequest)
		return
	}
	s.mu.Lock()
	s.model = req.Model
	s.hist = make([]api.Message, 0, 16)
	if s.cfg.System != "" {
		s.hist = append(s.hist, api.SystemMessage(s.cfg.System))
	}
	s.mu.Unlock()

	log.Printf("chat: switched to model %s (new session)", req.Model)
	writeJSON(w, map[string]bool{"ok": true})
}

// embedModelInfo is one row of the embedding-model settings block.
type embedModelInfo struct {
	ID       string `json:"id"`
	Reserved bool   `json:"reserved"`
	Ready    bool   `json:"ready"`
}

// embedModelList returns the current embedding model plus reserved Polza
// alternatives. Reserved rows are selectable only when POLZA_API_KEY is set.
func (s *Server) embedModelList() []embedModelInfo {
	base := s.cfg.EmbedModel
	if base == "" {
		base = config.DefaultEmbedModel
	}
	polzaReady := s.cfg.PolzaAPIKey != ""
	out := []embedModelInfo{{ID: base, Ready: true}}
	seen := map[string]bool{base: true}
	for _, m := range config.DefaultReservedEmbedModels {
		if seen[m] {
			continue
		}
		seen[m] = true
		out = append(out, embedModelInfo{ID: m, Reserved: true, Ready: polzaReady})
	}
	return out
}

// rerankModelList returns the currently selected reranker model plus all
// rerank models discovered on the main endpoint's /models (matched by name).
// If discovery fails, the list degrades to the current model only.
func (s *Server) rerankModelList() []string {
	current := s.currentRerankModel()
	out := []string{current}
	ctx, cancel := context.WithTimeout(context.Background(), modelRefreshTimeout)
	defer cancel()
	ids, err := s.client.ListModels(ctx)
	if err != nil {
		return out
	}
	seen := map[string]bool{current: true}
	for _, id := range ids {
		if strings.Contains(strings.ToLower(id), "rerank") && !seen[id] {
			seen[id] = true
			out = append(out, id)
		}
	}
	return out
}

// handleEmbedModels (GET) lists embedding models and reranker models;
// (POST) switches the embedding model {"model": "..."}, the reranker
// model {"rerank": "..."} or powers the local embedding model
// {"enabled": true|false} (сервер + предзагрузка весов / выгрузка,
// server/embedctl.go). After an embedding-model switch the existing
// index is stale: vectors from different models (and dimensions) are not
// comparable, so the UI asks to rebuild it. The reranker switch needs no
// rebuild — the model is used by the second search stage on the fly.
func (s *Server) handleEmbedModels(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet {
		writeJSON(w, map[string]any{
			"current": s.currentEmbedModel(),
			"models":  s.embedModelList(),
			// Состояние локальной модели эмбеддингов: тумблер вкл/выкл
			// в блоке и локальность endpoint'а для стиля списка моделей.
			"embed": s.embedModelStatus(),
			"rerank": map[string]any{
				"current": s.currentRerankModel(),
				"models":  s.rerankModelList(),
				"local":   s.mainEndpointLocal(),
			},
		})
		return
	}

	var req struct {
		Model   string `json:"model"`
		Rerank  string `json:"rerank"`
		Enabled *bool  `json:"enabled"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	// Тумблер «локальная модель эмбеддингов»: {"enabled": true|false}.
	if req.Enabled != nil {
		var err error
		if *req.Enabled {
			err = s.embedModelStart(r.Context())
		} else {
			err = s.embedModelStop()
		}
		if err != nil {
			log.Printf("embed-model: переключение (%v) не удалось: %v", *req.Enabled, err)
			http.Error(w, friendlyError(err, s.currentEmbedModel()), http.StatusBadGateway)
			return
		}
		writeJSON(w, map[string]any{"ok": true, "embed": s.embedModelStatus()})
		return
	}
	// Переключение модели реранкера: {"rerank": "..."}.
	if rr := strings.TrimSpace(req.Rerank); rr != "" {
		known := s.rerankModelList()
		valid := false
		for _, m := range known {
			if m == rr {
				valid = true
				break
			}
		}
		if !valid {
			http.Error(w, "unknown reranker model (доступны: "+strings.Join(known, ", ")+")", http.StatusBadRequest)
			return
		}
		s.mu.Lock()
		s.rerankModel = rr
		s.mu.Unlock()
		log.Printf("index: switched reranker model to %s", rr)
		writeJSON(w, map[string]any{"ok": true, "rerank": rr})
		return
	}

	req.Model = strings.TrimSpace(req.Model)
	valid := false
	for _, m := range s.embedModelList() {
		if m.ID != req.Model {
			continue
		}
		if !m.Ready {
			http.Error(w, "reserved-модель недоступна: задайте POLZA_API_KEY (или AI_POLZA_API_KEY) в окружении", http.StatusServiceUnavailable)
			return
		}
		valid = true
		break
	}
	if !valid {
		http.Error(w, "unknown embedding model", http.StatusBadRequest)
		return
	}

	s.mu.Lock()
	s.embedModel = req.Model
	s.mu.Unlock()
	log.Printf("index: switched embedding model to %s", req.Model)
	writeJSON(w, map[string]any{
		"ok":            true,
		"model":         req.Model,
		"needs_reindex": true,
	})
}

type historyMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

func (s *Server) handleHistory(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	msgs := make([]historyMessage, 0, len(s.hist))
	for _, m := range s.hist {
		if m.Role == "system" {
			continue
		}
		msgs = append(msgs, historyMessage{Role: m.Role, Content: m.Content})
	}
	s.mu.Unlock()
	writeJSON(w, map[string]any{"messages": msgs})
}

// handleDebug returns the JSON of the last API request and response for the
// "Детали" side panel.
func (s *Server) handleDebug(w http.ResponseWriter, r *http.Request) {
	request, response := s.clientFor(s.currentModel()).LastExchange()
	s.mu.Lock()
	detail := s.lastDetail
	rag := s.lastRag
	steps := append([]tools.RunStep(nil), s.lastSteps...)
	tokens := s.lastTokens
	prompt := s.lastPrompt
	completion := s.lastCompletion
	timeMS := s.lastTimeMS
	s.mu.Unlock()

	out := map[string]any{
		"request":           request,
		"response":          response,
		"steps":             steps,
		"tokens":            tokens,
		"prompt_tokens":     prompt,
		"completion_tokens": completion,
		"time_ms":           timeMS,
		"scheduler":         schedulerRuns(),
		"bench":             benchDebugSection(),
	}
	if detail != "" {
		out["detail"] = json.RawMessage(detail)
	}
	if rag != "" {
		out["rag"] = json.RawMessage(rag)
	}
	writeJSON(w, out)
}

// schedRun — одна запись журнала планировщика в панели «Детали».
type schedRun struct {
	Job    string    `json:"job"`
	ID     string    `json:"id"`
	At     time.Time `json:"at"`
	OK     bool      `json:"ok"`
	DurMS  int64     `json:"dur_ms"`
	Answer string    `json:"answer,omitempty"`
	Error  string    `json:"error,omitempty"`
}

// schedulerJournalLimit — сколько свежих запусков показываем в журнале
// планировщика панели «Детали».
const schedulerJournalLimit = 30

// schedulerRuns собирает последние запуски всех задач планировщика в один
// журнал (свежие сверху) для панели «Детали». Планировщик выключен или задач
// нет — пустой список.
func schedulerRuns() []schedRun {
	sched := scheduler.Default()
	if sched == nil {
		return []schedRun{}
	}
	var runs []schedRun
	for _, job := range sched.List() {
		for _, r := range sched.Results(job.ID) {
			runs = append(runs, schedRun{
				Job:    job.Name,
				ID:     job.ID,
				At:     r.At,
				OK:     r.OK,
				DurMS:  r.DurMS,
				Answer: r.Answer,
				Error:  r.Error,
			})
		}
	}
	if runs == nil {
		return []schedRun{}
	}
	sort.Slice(runs, func(i, j int) bool { return runs[i].At.After(runs[j].At) })
	if len(runs) > schedulerJournalLimit {
		runs = runs[:schedulerJournalLimit]
	}
	return runs
}

// imageMarkdown собирает уникальные веб-пути картинок из шагов прогона
// (RunStep.Images, относительные "/files/<имя>") в markdown-блок
// «![карта](base/…)», который фронтенд рендерит инлайновой картинкой.
func imageMarkdown(steps []tools.RunStep, base string) string {
	seen := make(map[string]bool, 4)
	var b strings.Builder
	for _, st := range steps {
		for _, img := range st.Images {
			if img == "" || seen[img] {
				continue
			}
			seen[img] = true
			b.WriteString("\n\n![карта](")
			b.WriteString(base)
			b.WriteString(img)
			b.WriteString(")")
		}
	}
	return b.String()
}

// fileDir — источник каталога картинок (mcpclient.ImagesDir); переменная
// для тестов.
var fileDir = mcpclient.ImagesDir

// handleFile раздаёт файлы из каталога изображений MCP-инструментов
// (mcpclient.ImagesDir): SVG-карты chart_render и другие картинки, показанные
// в сообщениях чата. Раздаётся только содержимое этого каталога.
func (s *Server) handleFile(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	if name == "" || name != filepath.Base(name) || strings.Contains(name, "/") || strings.Contains(name, "\\") {
		http.NotFound(w, r)
		return
	}
	path := filepath.Join(fileDir(), name)
	info, err := os.Stat(path)
	if err != nil || info.IsDir() {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	http.ServeFile(w, r, path)
}

// setTrace stores the interaction steps and token/duration accounting of the
// last chat run for the "Детали" panel.
func (s *Server) setTrace(steps []tools.RunStep, prompt, completion, tokens int, timeMS int64) {
	s.mu.Lock()
	s.lastSteps = append([]tools.RunStep(nil), steps...)
	s.lastPrompt = prompt
	s.lastCompletion = completion
	s.lastTokens = tokens
	s.lastTimeMS = timeMS
	s.mu.Unlock()
}

// clearTrace resets the stored trace at the start of a chat request.
func (s *Server) clearTrace() {
	s.mu.Lock()
	s.lastSteps = nil
	s.lastTokens = 0
	s.lastPrompt = 0
	s.lastCompletion = 0
	s.lastTimeMS = 0
	s.mu.Unlock()
}

// setDetail stores the last error/limit detail as compact JSON for the
// "Детали" panel. Must be called without holding s.mu (it acquires it).
func (s *Server) setDetail(d map[string]any) {
	if d == nil {
		return
	}
	b, err := json.Marshal(d)
	if err != nil {
		return
	}
	s.mu.Lock()
	s.lastDetail = string(b)
	s.mu.Unlock()
}

// clearDetail resets the stored detail at the start of a chat request.
func (s *Server) clearDetail() {
	s.mu.Lock()
	s.lastDetail = ""
	s.mu.Unlock()
}

func (s *Server) handleReset(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	s.hist = make([]api.Message, 0, 16)
	if s.cfg.System != "" {
		s.hist = append(s.hist, api.SystemMessage(s.cfg.System))
	}
	s.mu.Unlock()
	writeJSON(w, map[string]bool{"ok": true})
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Message   string `json:"message"`
		Format    string `json:"format"`
		MaxTokens int    `json:"maxTokens"`
		Timeout   int    `json:"timeout"` // допустимый таймаут ответа, секунды (5..30)
		MaxRounds int    `json:"maxRounds"`
		Schema    string `json:"schema"`
		Stop      string `json:"stop"`
		RAG       *bool  `json:"rag"` // тумблер UI; nil → брать AI_RAG из конфига
		// Перекрытия ступеней поиска (тумблеры UI «Индекса»): nil → конфиг.
		Rerank  *bool `json:"rerank"`
		Lexical *bool `json:"lex"`
		Rewrite *bool `json:"rewrite"`
		// History — сколько последних реплик диалога уходит модели перед
		// поиском, чтобы восстановить полный вопрос из неполного («а как
		// это настроить?»). Ползунок UI; nil → AI_REWRITE_HISTORY; 0 — выкл.
		History *int `json:"history"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	req.Message = strings.TrimSpace(req.Message)
	if req.Message == "" {
		http.Error(w, "message is empty", http.StatusBadRequest)
		return
	}

	format := normalizeFormat(req.Format)
	maxTokens := s.defaultMaxTokens()
	if req.MaxTokens > 0 {
		maxTokens = req.MaxTokens
	}
	if maxTokens < 1 {
		maxTokens = 1
	}
	if maxTokens > 15000 {
		maxTokens = 15000
	}

	// Максимальное количество циклов вызова инструментов: клиент задаёт 1..10
	// (ползунок), по умолчанию 6.
	maxRounds := clampRounds(req.MaxRounds)

	// Допустимый таймаут ответа: клиент задаёт 5..100 секунд (по умолчанию 90).
	timeout := s.noReplyTimeout
	if req.Timeout > 0 {
		secs := req.Timeout
		if secs < 5 {
			secs = 5
		}
		if secs > 30 {
			secs = 30
		}
		timeout = time.Duration(secs) * time.Second
	}

	// JSON Schema formats require a non-empty, valid JSON Schema.
	req.Schema = strings.TrimSpace(req.Schema)
	if format == "jsonschema" || format == "jsonschema_structured" {
		if req.Schema == "" {
			http.Error(w, "Для формата JSON Schema нужна схема", http.StatusBadRequest)
			return
		}
		if !json.Valid([]byte(req.Schema)) {
			http.Error(w, "Некорректный JSON Schema", http.StatusBadRequest)
			return
		}
	}

	s.clearDetail()
	s.clearTrace()
	s.clearRag()

	model := s.currentModel()

	// Быстрая честная ошибка вместо таймаута: локальная модель выключена
	// тумблером (сервер остановлен). Проверяем только модели основного
	// (локального) endpoint'а и только явный «connection refused» — любые
	// сомнения трактуются в пользу запроса. Исключение Task30: если роутер
	// активен и облако доступно, локальный сбой не отклоняет запрос —
	// он уйдёт в облако (эскалация по ошибке локальной модели).
	routerActive := s.cfg.Router && s.cloud != nil && s.routerMode() == "auto"
	cloudProbe := routerActive && s.cloudAvailable(r.Context())
	if (!routerActive || !cloudProbe) && s.clientFor(model) == s.client {
		if root := s.ollamaRootURL(); ollamaRootIsLoopback(root) && ollamaRefused(root) {
			log.Printf("chat: отклонён (503): локальная модель выключена тумблером")
			http.Error(w, "локальная модель выключена — включите тумблер «локальная модель» в блоке «Модели»", http.StatusServiceUnavailable)
			return
		}
	}

	// Слот генерации (ёмкость 1) захватывается до записи в историю: пока
	// идёт генерация, новый запрос отклоняется сразу и честно (HTTP 409) —
	// он не молчит в очереди и не оставляет «висящий» след в истории.
	select {
	case s.genCh <- struct{}{}:
		defer func() { <-s.genCh }()
	default:
		log.Printf("chat: отклонён (409): предыдущий запрос ещё выполняется")
		http.Error(w, "предыдущий запрос ещё выполняется — подождите его завершения или остановите кнопкой ⏹", http.StatusConflict)
		return
	}

	s.mu.Lock()
	s.hist = append(s.hist, api.UserMessage(req.Message))
	messages := append([]api.Message(nil), s.hist...)
	s.mu.Unlock()

	// Окно истории по токенам (Task28, стратегия из Task12): длинный
	// диалог не должен раздувать промпт сверх бюджета — старые реплики
	// выбрасываются с головы, вопрос и системное сообщение сохраняются.
	messages, histDropped, histTokens := historyWindow(messages, s.cfg.HistMaxTokens)
	if histDropped > 0 {
		log.Printf("chat: окно истории: выброшено %d старых реплик (%d/%d токенов бюджета)",
			histDropped, histTokens, s.cfg.HistMaxTokens)
	}

	// Холодный старт обрабатывается в стороже́м таймере ниже: если «первый
	// токен» не пришёл вовремя, прежде чем прерывать запрос проверяем,
	// не грузится ли модель в память (тогда даём ещё одну отсрочку).

	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.Timeout)
	defer cancel()

	// RAG-автопоиск: вопрос → релевантные чанки индекса → объединение с
	// вопросом. История хранит чистый вопрос (s.hist); дополненная копия
	// заменяет текст последнего пользовательского сообщения только в этом
	// запросе. В поиск уходит восстановленный из истории полный вопрос
	// (ступень condense, N последних реплик — ползунок UI), а не голый
	// неполный вопрос. Ошибка или пустой результат поиска → обычный чат
	// без контекста.
	ragOn := s.ragEnabled(req.RAG)
	chunks := 0 // найденные чанки локального индекса (для роутера: приватность)
	if ragOn {
		ov := ragOverrides{Rerank: req.Rerank, Lexical: req.Lexical, Rewrite: req.Rewrite, History: req.History}
		// Хвост диалога до нового вопроса: messages завершается вопросом,
		// который передаётся отдельно (ragAugment → condenseQuery).
		histTail := messages[:maxInt(len(messages)-1, 0)]
		augmented, info := s.ragAugment(ctx, req.Message, histTail, ov)
		if n, ok := info["chunks"].(int); ok {
			chunks = n
		}
		info["history"] = map[string]any{
			"messages": len(messages), "dropped": histDropped,
			"tokens": histTokens, "budget": s.cfg.HistMaxTokens,
		}
		if augmented != req.Message {
			augmentLastUserMessage(messages, augmented)
		}
		s.setRag(info)
	}

	// --- Task30: маршрутизация запроса (двухмодельный роутер) ---
	// Классификатор в коде (не в промпте) решает: локальная модель или
	// облако. Сначала всегда локальная; облако — по правилам классификатора
	// или после провала проверки локального ответа судьёй.
	var ri routerInfo
	cloudUp := false
	escalatable := false
	if s.cfg.Router && s.cloud != nil {
		mode := s.routerMode()
		cloudUp = s.cloudAvailable(ctx)
		s.setRouterOffline(!cloudUp)
		private := ragOn && chunks > 0
		q := routeQuery{messages: messages, message: req.Message, ragOn: ragOn, chunks: chunks, format: format, maxRounds: maxRounds}
		target, reason := routeTarget(q, s.cfg.Router, mode, s.cfg.RouterLongCtx, cloudUp)
		ri = routerInfo{Enabled: true, Mode: mode, Offline: !cloudUp, Target: target, Reason: reason}
		if target == targetCloud {
			// Облако напрямую: стримим сразу в ответ.
			model = s.currentCloudModel()
		} else {
			// Локальная модель. Эскалация возможна, только когда облако
			// доступно и ответ не опирается на приватные данные: контекст
			// локального индекса не должен покидать устройство (правило
			// приватности сильнее эскалации).
			escalatable = cloudUp && !private
			if private {
				ri.Reason = reasonPrivateRAG
			}
		}
	}

	// Abort the request if the model produces no output within the allowed timeout.
	// Any generation counts as alive: visible content or the reasoning trace.
	// Холодный старт: прежде чем прерывать, проверяем /api/ps — если модель
	// ещё не в памяти, значит она грузится (это занимает секунды), и даём
	// одну отсрочку modelLoadGrace вместо мгновенного отмены.
	first := make(chan struct{})
	var firstOnce sync.Once
	aborted := make(chan struct{})
	activity := func() { firstOnce.Do(func() { close(first) }) }
	watchdogTotal := timeout
	go func() {
		timer := time.NewTimer(timeout)
		defer timer.Stop()
		graced := false
		for {
			select {
			case <-first:
				// First delta arrived; the model is alive.
				return
			case <-ctx.Done():
				return
			case <-timer.C:
				if !graced && s.modelProbablyLoading(model) {
					graced = true
					watchdogTotal += modelLoadGrace
					log.Printf("chat: модель %q не в памяти — похоже, грузится; отсрочка сторожа на %s", model, modelLoadGrace)
					timer.Reset(modelLoadGrace)
					continue
				}
				// Пока проверяли статус (сетевой запрос), мог прийти первый
				// токен или отмениться контекст — не рвём работающий запрос.
				select {
				case <-first:
					return
				case <-ctx.Done():
					return
				default:
				}
				close(aborted)
				log.Printf("chat: no response from model %q within %s; aborted", model, watchdogTotal)
				return
			}
		}
	}()

	// genCtx — контекст генерации с «причиной» отмены: тумблер локальной
	// модели останавливает её с errModelStopped, и обработчик ошибки ниже
	// отличает это и от отключения клиента, и от сторожевого таймаута.
	// Родительский ctx (таймаут + отключение клиента) не меняется.
	genCtx, genCancel := context.WithCancelCause(ctx)
	s.setCurrentGen(genCancel)
	// Сторож сработал: при возможной эскалации отменяется только генерация
	// локальной модели (genCtx) — родительский ctx остаётся живым, чтобы
	// запрос можно было переиграть в облаке (модель эскалации роутера).
	// Без эскалации — прежнее поведение: отмена всего запроса.
	go func() {
		select {
		case <-aborted:
			if escalatable {
				genCancel(errWatchdogTimeout)
			} else {
				cancel()
			}
		case <-ctx.Done():
		}
	}()
	defer func() {
		// Порядок важен: снимаем cancel до освобождения слота genCh
		// (defer'ы выполняются LIFO), чтобы тумблер не отменил чужую
		// следующую генерацию. Повторный cancel — no-op.
		s.clearCurrentGen()
		genCancel(context.Canceled)
	}()

	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	flusher, canFlush := w.(http.Flusher)

	// The status is sent lazily: if the API fails before the first token,
	// we can still answer with a real error code.
	//
	// Task30: при возможной эскалации (маршрут «локальная + облако доступно»)
	// локальный ответ копится в буфере и уходит пользователю только после
	// проверки судьёй — переиграть стрим задним числом нельзя. Прямой стрим —
	// когда маршрут сразу в облако или эскалация невозможна.
	var answer strings.Builder
	wrote := false
	buffered := escalatable
	writeDelta := func(delta string) {
		firstOnce.Do(func() { close(first) })
		answer.WriteString(delta)
		if buffered {
			return
		}
		if !wrote {
			w.WriteHeader(http.StatusOK)
			wrote = true
		}
		_, _ = io.WriteString(w, delta)
		if canFlush {
			flusher.Flush()
		}
	}
	flushBuffer := func() {
		if !buffered || wrote {
			return
		}
		w.WriteHeader(http.StatusOK)
		wrote = true
		_, _ = io.WriteString(w, answer.String())
		if canFlush {
			flusher.Flush()
		}
		buffered = false
	}
	escalateToCloud := func(reason string) {
		// Сброс локального результата: буфер не отдаётся пользователю,
		// ответ генерируется заново в облаке и стримится напрямую.
		answer.Reset()
		model = s.currentCloudModel()
		buffered = false
		escalatable = false
		ri.Escalated = true
		ri.Reason = reason
		log.Printf("router: эскалация в облако %q (%s)", model, reason)
	}

	// Run the tool-calling loop: the model may call get_current_time / roll_dice
	// (and have the results fed back) before delivering a plain answer. The
	// final text is streamed to the browser through writeDelta; intermediate
	// tool exchanges stay internal. Each round's token usage is accumulated so
	// the "Детали" panel can show the total.
	start := time.Now()
	var used api.Usage
	// Набор инструментов зависит от режима RAG: при выключенном RAG модель
	// не видит search_index — контекст не подмешивается и самостоятельный
	// поиск по индексу на этот запрос полностью отключается.
	toolDefs := tools.All()
	if !ragOn {
		toolDefs = tools.AllExcept("search_index")
	}
	round := func(ctx context.Context, conv []api.Message) (string, []api.ToolCall, error) {
		content, calls, err := s.clientFor(model).StreamChatToolCalls(ctx, model, conv, maxTokens, writeDelta, activity, api.Option{
			ResponseFormat: format,
			Schema:         req.Schema,
			Stop:           req.Stop,
			Tools:          toolDefs,
		})
		u := s.clientFor(model).LastUsage()
		used.PromptTokens += u.PromptTokens
		used.CompletionTokens += u.CompletionTokens
		used.TotalTokens += u.TotalTokens
		return content, calls, err
	}
	// Приватность/стоимость: сколько символов уходит в облако на этом
	// маршруте (метрика «сколько данных покинуло устройство»).
	cloudChars := func() int {
		total := 0
		for _, m := range messages {
			total += len(m.Content)
		}
		return total
	}
	if ri.Enabled && ri.Target == targetCloud {
		ri.PromptChars = cloudChars()
	}

	// Вызовы инструментов в чат не выводятся: пользователь видит только
	// итоговое сообщение модели. Что происходило (инструменты, аргументы,
	// результаты, тайминги) — в панели «Детали» (setTrace после финального
	// запуска ниже).
	reply, steps, err := tools.RunLoop(genCtx, round, messages, maxRounds)

	// --- Task30: проверка локального ответа и эскалация в облако ---
	if err == nil && escalatable {
		// Судья (локальная модель): отвечает ли ответ на вопрос. Ошибка
		// вызова судьи не трактуется как плохой ответ — иначе падение
		// судьи уводило бы запросы в облако без причины.
		judgeCtx, judgeCancel := context.WithTimeout(ctx, 60*time.Second)
		ok, verdict, jerr := s.routerJudge(judgeCtx, req.Message, reply)
		judgeCancel()
		ri.Validated = ok && jerr == nil
		ri.Verdict = verdict
		if jerr == nil && !ok {
			escalateToCloud(reasonJudgeFail)
			ri.PromptChars = cloudChars()
			reply, steps, err = tools.RunLoop(genCtx, round, messages, maxRounds)
		}
	} else if err != nil && escalatable {
		// Локальная модель упала или не уложилась в сторожевый таймаут (не
		// клиент: отключение клиента отменяет весь ctx) — пробуем облако тем
		// же genCtx (родительский ctx жив).
		genStopped := errors.Is(context.Cause(genCtx), errModelStopped)
		watchTimedOut := errors.Is(context.Cause(genCtx), errWatchdogTimeout)
		if !genStopped && (watchTimedOut || !errors.Is(err, context.Canceled)) {
			reason := reasonLocalErr
			if watchTimedOut {
				reason = reasonTimeout
			}
			escalateToCloud(reason)
			ri.PromptChars = cloudChars()
			if watchTimedOut {
				// Старый genCtx отменён сторожем — для облака нужен новый;
				// родительский ctx жив, потому что при эскалации сторож
				// отменяет только локальную генерацию.
				genCtx, genCancel = context.WithCancelCause(ctx)
				s.setCurrentGen(genCancel)
			}
			reply, steps, err = tools.RunLoop(genCtx, round, messages, maxRounds)
		}
	}
	s.setTrace(steps, used.PromptTokens, used.CompletionTokens, used.TotalTokens, time.Since(start).Milliseconds())

	// Локальный ответ принят судьёй — буфер уходит пользователю одним
	// куском (дальнейший стрим, например imageMarkdown, идёт напрямую).
	if err == nil && buffered {
		flushBuffer()
	}

	// Картинки из результатов MCP-инструментов (например, chart_render)
	// показываем в самом сообщении: дописываем ссылки на раздачу /files/
	// в конец стрима и в историю. Абсолютный URL на хост запроса, чтобы
	// сработал рендер «URL картинки отдельной строкой» во фронтенде.
	if err == nil {
		if extra := imageMarkdown(steps, "http://"+r.Host); extra != "" {
			writeDelta(extra)
			reply += extra
		}
	}

	isAborted := false
	select {
	case <-aborted:
		isAborted = true
	default:
	}

	// finishRouter — итог маршрутизации (модель, финал, токены, латентность)
	// для GET /api/router/last и бейджа UI.
	finishRouter := func() {
		if !ri.Enabled {
			return
		}
		if model == s.currentCloudModel() {
			ri.Final = targetCloud
		} else {
			ri.Final = targetLocal
		}
		ri.Model = model
		ri.PromptTokens = used.PromptTokens
		ri.CompletionTokens = used.CompletionTokens
		ri.LatencyMS = time.Since(start).Milliseconds()
		s.setRouterLast(ri)
		log.Printf("router: маршрут %s → финал %s, модель %s (%s), validated=%v",
			ri.Target, ri.Final, ri.Model, ri.Reason, ri.Validated)
	}

	s.mu.Lock()
	if err != nil {
		// Drop the failed user turn so it can be retried.
		if n := len(s.hist); n > 0 && s.hist[n-1].Role == "user" {
			s.hist = s.hist[:n-1]
		}
		s.mu.Unlock()

		// Отмена контекста без сторожевого таймера = отключился клиент
		// (закрыл вкладку / нажал ⏹): генерация остановлена, это штатно.
		// Причина errModelStopped = тумблер локальной модели выключили во
		// время генерации (эмуляция падения модели) — показываем это.
		genStopped := errors.Is(context.Cause(genCtx), errModelStopped)
		wasCanceled := !isAborted && !genStopped && errors.Is(err, context.Canceled)
		if wasCanceled {
			log.Printf("chat: клиент отключился — останавливаю генерацию модели %q", model)
		}
		if genStopped {
			log.Printf("chat: генерация модели %q остановлена тумблером локальной модели", model)
		}

		friendly := friendlyError(err, model)
		if genStopped {
			friendly = "генерация остановлена: локальная модель выключена тумблером"
		}
		if isAborted && !ri.Escalated {
			s.setDetail(map[string]any{
				"type":          "no_response",
				"finish_reason": "timeout",
				"max_tokens":    maxTokens,
				"summary":       "Модель не ответила за " + watchdogTotal.String(),
				"detail":        fmt.Sprintf("Модель не вернула ни одного токена за %s — запрос был отменён.", watchdogTotal),
			})
		} else if genStopped {
			s.setDetail(map[string]any{
				"type":    "model_stopped",
				"summary": "Модель остановлена",
				"detail":  "Генерация прервана: локальная модель выключена тумблером и выгружена из памяти.",
			})
		} else if wasCanceled {
			s.setDetail(map[string]any{
				"type":    "canceled",
				"summary": "Генерация остановлена",
				"detail":  "Клиент отключился или остановил генерацию — запрос к модели отменён.",
			})
		} else {
			s.setDetail(map[string]any{
				"type":    "api_error",
				"summary": friendly,
				"detail":  err.Error(),
			})
		}

		if !wrote {
			if isAborted && !ri.Escalated {
				finishRouter()
				http.Error(w, fmt.Sprintf("Модель не ответила за %s. Запрос отменён.", watchdogTotal), http.StatusGatewayTimeout)
				return
			}
			finishRouter()
			http.Error(w, friendly, http.StatusBadGateway)
			return
		}
		finishRouter()
		fmt.Fprintf(w, "\n\n[ошибка: %s]", friendly)
		return
	}
	// If a stop sequence was requested, make sure the chat gets exactly the
	// text generated before it, even if a provider echoes the stop token.
	if req.Stop != "" {
		reply = strings.TrimSuffix(reply, req.Stop)
	}
	if strings.TrimSpace(reply) != "" {
		s.hist = append(s.hist, api.AssistantMessage(reply))
	} else if len(s.hist) > 0 && s.hist[len(s.hist)-1].Role == "user" {
		// The model produced no visible content (for example a stop sequence
		// hit inside the reasoning trace). Drop the just-appended user message
		// so it does not linger as an orphan and bloat later requests.
		s.hist = s.hist[:len(s.hist)-1]
	}
	s.mu.Unlock()

	// Detect schema violations and token-limit truncation so the "Детали"
	// panel can surface an error block and the chat can log a short message.
	finish := s.clientFor(model).LastFinishReason()
	var detail map[string]any
	switch {
	case finish == "length":
		detail = map[string]any{
			"type":          "token_limit",
			"finish_reason": "length",
			"max_tokens":    maxTokens,
			"summary":       "Ответ превысил лимит токенов",
			"detail":        fmt.Sprintf("Модель остановилась по лимиту в %d токенов, не завершив ответ.", maxTokens),
		}
	case (format == "jsonschema" || format == "jsonschema_structured") && reply != "" && !json.Valid([]byte(reply)):
		detail = map[string]any{
			"type":    "schema_violation",
			"summary": "Ответ не соответствует JSON-схеме",
			"detail":  "Модель вернула не JSON несмотря на требование JSON Schema.",
			"content": reply,
		}
	}
	if detail != nil {
		s.setDetail(detail)
	}

	finishRouter()

	if !wrote {
		// Empty answer: still finish the stream properly.
		w.WriteHeader(http.StatusOK)
	}
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
}
