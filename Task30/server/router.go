// Двухмодельный роутер (Task30): приложение работает и с локальной моделью
// (Ollama), и с облачной — и само решает, какую использовать. Правило
// маршрутизации задано в коде (классификатор ниже), а не в промпте.
//
// Правила (в порядке проверки):
//  1. режим local_only или выключенный роутер          → локальная;
//  2. облако недоступно (нет сети / прокси не отвечает) → локальная (offline);
//  3. RAG нашёл чанки локального индекса (приватные данные) → локальная;
//  4. длинный контекст (больше AI_ROUTER_LONG_CTX токенов) → облако;
//  5. строгий формат JSON / JSON Schema (высокая точность)  → облако;
//  6. маркеры сложности в вопросе / много циклов инструментов → облако;
//  7. всё остальное — простые задачи                   → локальная.
//
// Локальный ответ сначала проверяется судьёй (LLM-валидатор качества): если
// ответ не отвечает на вопрос — запрос уходит в облако. Ключ облачного API
// в клиентском приложении не хранится: облако доступно только через свой
// прокси cmd/router-proxy (AI_CLOUD_PROXY_URL + AI_PROXY_TOKEN).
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
	"regexp"
	"strings"
	"sync"
	"time"

	"ai-chat-go/api"
)

// routerJudgeMaxTokens — бюджет вердикта судьи (короткий JSON, но qwen
// тратит сотни токенов на reasoning — см. quizValidateMaxTokens).
const routerJudgeMaxTokens = 4000

// routerJudgePrompt — судья качества: без «ожидаемого ответа» (в отличие от
// quizValidatePrompt), оценивает только отвечает ли ответ на вопрос.
const routerJudgePrompt = `Ты — строгий проверяющий ответов ассистента. Дан вопрос пользователя и ответ ассистента. Оцени, отвечает ли ответ на вопрос: по существу, без выдуманных фактов, без внутреннего противоречия и без неоправданного отказа («не знаю», когда вопрос простой). Не оценивай стиль, длину и оформление. Отказ «не знаю» из-за отсутствия данных — нормально, только если вопрос требует знаний, которых нет. Верни JSON-объект вида {"correct": true|false, "comment": "краткое объяснение по-русски"} и ничего, кроме него.`

// complexMarkers — маркеры сложных задач в вопросе: анализ, сравнение,
// рефакторинг, написание кода/тестов, проектирование. Чисто лексическое
// правило в коде — никаких промптов на этапе маршрутизации.
var complexMarkers = regexp.MustCompile(`(?i)проанализир|сравни|разбер[иі]\s|рефактор|отрефакторь|оптимизир|архитектур|задизайни|спроектируй|придумай\s+решение|напиши\s+(код|скрипт|тест|функцию|программ|класс|модуль)|реализуй|отладь|почему\s+(не\s+)?(работает|падает|ломается)|исправь\s+ошибку|error|bug|stack\s?trace|алгоритм`)

// cloudProbeCacheTTL — как долго живёт результат проверки доступности
// облака: частые запросы не должны долбить прокси, а переключение
// онлайн/офлайн замечается в пределах этой секунды.
const cloudProbeCacheTTL = 10 * time.Second

// routerTargets — имена целевых моделей роутера.
const (
	targetLocal = "local"
	targetCloud = "cloud"
)

// routerReasons — человекочитаемые причины маршрута (показываются в UI).
const (
	reasonLocalOnly  = "режим local_only — облако отключено пользователем"
	reasonRouterOff  = "роутер выключен"
	reasonOffline    = "нет сети или прокси недоступен — только локальная модель"
	reasonPrivateRAG = "приватные данные из локального индекса — не покидают устройство"
	reasonLongCtx    = "длинный контекст — превышен порог токенов"
	reasonPrecise    = "строгий формат JSON — повышенная точность"
	reasonComplex    = "сложная задача — по маркерам вопроса"
	reasonSimple     = "простая задача — локальная модель"
	reasonJudgeFail  = "локальный ответ не прошёл проверку — отправлен в облако"
	reasonLocalErr   = "локальная модель недоступна — отправлен в облако"
	reasonTimeout    = "локальная модель не ответила за отведённое время — отправлено в облако"
)

// errWatchdogTimeout — причина отмены genCtx сторожевым таймером «первого
// токена». Отличает таймаут локальной модели от отключения клиента: таймаут
// при доступном облаке эскалирует в облачную модель, отключение клиента — нет.
var errWatchdogTimeout = errors.New("watchdog: нет первого токена за отведённое время")

// routerInfo — итог маршрутизации последнего запроса (GET /api/router/last).
type routerInfo struct {
	Enabled          bool   `json:"enabled"`
	Mode             string `json:"mode"` // auto | local_only
	Offline          bool   `json:"offline"`
	Target           string `json:"target"` // local | cloud (начальное решение)
	Final            string `json:"final"`  // local | cloud (после эскалации)
	Reason           string `json:"reason"`
	Escalated        bool   `json:"escalated"`
	Validated        bool   `json:"validated"`      // прошёл ли судью (для локального маршрута)
	Verdict          string `json:"verdict"`        // комментарий судьи
	Model            string `json:"model"`          // фактическая модель ответа
	PromptTokens     int    `json:"prompt_tokens"`  // суммарно все фазы
	CompletionTokens int    `json:"completion_tokens"`
	PromptChars      int    `json:"prompt_chars"`   // символы, ушедшие в облако (приватность)
	LatencyMS        int64  `json:"latency_ms"`
}

// routeQuery — вход классификатора.
type routeQuery struct {
	messages  []api.Message
	message   string
	ragOn     bool
	chunks    int    // найденные чанки локального индекса
	format    string // "" | json | jsonschema | jsonschema_structured
	maxRounds int
}

// routerState — состояние роутера на Server: режим (с перезаписью из UI),
// кэш проверки доступности облака, итог последнего запроса.
type routerState struct {
	mu         sync.Mutex
	mode       string // auto | local_only (runtime-переключатель UI)
	offline    bool
	probeAt    time.Time
	probeErr   error
	cloudModel string // облачная модель роутера (runtime-выбор UI); "" → cfg.CloudModel
	last       routerInfo
	hasLast    bool
}

// routeTarget — чистый классификатор: куда направить запрос. Возвращает
// целевой объект (targetLocal/targetCloud) и причину для UI/логов.
// cloudUp — «облако доступно сейчас» (передаётся снаружи для тестируемости).
func routeTarget(q routeQuery, enabled bool, mode string, longCtx int, cloudUp bool) (string, string) {
	if !enabled {
		return targetLocal, reasonRouterOff
	}
	if mode == "local_only" {
		return targetLocal, reasonLocalOnly
	}
	if !cloudUp {
		return targetLocal, reasonOffline
	}
	// Приватные данные: RAG нашёл релевантные чанки локального индекса —
	// контекст с ними не должен уходить в облако.
	if q.ragOn && q.chunks > 0 {
		return targetLocal, reasonPrivateRAG
	}
	// Длинный контекст: суммарные токены диалога против порога.
	if longCtx > 0 && estimateTokensMessages(q.messages) > longCtx {
		return targetCloud, reasonLongCtx
	}
	// Строгий формат: JSON/JSON Schema требует высокой точности.
	switch q.format {
	case "json", "jsonschema", "jsonschema_structured":
		return targetCloud, reasonPrecise
	}
	// Сложная задача: маркеры в вопросе или много циклов инструментов.
	if complexMarkers.MatchString(q.message) || q.maxRounds > 6 {
		return targetCloud, reasonComplex
	}
	return targetLocal, reasonSimple
}

// estimateTokensMessages — грубая оценка токенов набора сообщений
// (символы/4 — та же метрика, что у indexer.EstimateTokens).
func estimateTokensMessages(messages []api.Message) int {
	total := 0
	for _, m := range messages {
		total += len(m.Content)
	}
	return total / 4
}

// cloudAvailable проверяет доступность облака с кэшем. Endpoint пробы
// зависит от выбранной облачной модели: extra-модели (GPUStack) проверяются
// запросом списка моделей к их провайдеру, остальные — /health своего прокси.
func (s *Server) cloudAvailable(ctx context.Context) bool {
	if s.cloud == nil {
		return false
	}
	model := s.currentCloudModel() // до захвата router.mu
	s.router.mu.Lock()
	defer s.router.mu.Unlock()
	if time.Since(s.router.probeAt) < cloudProbeCacheTTL {
		return s.router.probeErr == nil
	}
	var ok bool
	if s.isExtra(model) {
		cctx, cancel := context.WithTimeout(ctx, 1200*time.Millisecond)
		defer cancel()
		_, err := s.extra.ListModels(cctx)
		ok = err == nil
		s.router.probeErr = map[bool]error{true: nil, false: err}[ok]
	} else {
		if s.cfg.CloudProxyURL == "" {
			return false
		}
		ok = probeProxy(ctx, s.cfg.CloudProxyURL, s.cfg.CloudToken)
		s.router.probeErr = map[bool]error{true: nil, false: fmt.Errorf("прокси недоступен")}[ok]
	}
	s.router.probeAt = time.Now()
	return ok
}

// probeProxy — сам запрос /health: короткий таймаут, заголовок токена.
func probeProxy(parent context.Context, proxyURL, token string) bool {
	ctx, cancel := context.WithTimeout(parent, 1200*time.Millisecond)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(proxyURL, "/")+"/health", nil)
	if err != nil {
		return false
	}
	if token != "" {
		req.Header.Set("X-Proxy-Token", token)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

// routerJudge — судья качества локального ответа: отвечает ли ответ на
// вопрос. Возвращает (ok, комментарий судьи, ошибка вызова). Ошибка вызова
// не трактуется как «плохой ответ» (иначе падение судьи уведёт запрос в
// облако без причины): вызывающий решает сам.
func (s *Server) routerJudge(ctx context.Context, question, answer string) (bool, string, error) {
	messages := []api.Message{
		api.SystemMessage(routerJudgePrompt),
		api.UserMessage("Вопрос пользователя:\n" + question + "\n\nОтвет ассистента:\n" + answer),
	}
	opt := api.Option{ResponseFormat: "jsonschema_structured", Schema: quizVerdictSchema}
	var verdict quizVerdict
	_, err := s.chatJSONWithRetry(ctx, s.currentModel(), messages, routerJudgeMaxTokens, &opt, &verdict, func() error {
		if verdict.Correct == nil {
			return fmt.Errorf("в вердикте нет поля correct")
		}
		return nil
	}, nil)
	if err != nil {
		return false, "судья недоступен: " + err.Error(), err
	}
	return *verdict.Correct, verdict.Comment, nil
}

// routerMode возвращает действующий режим (runtime-переключатель важнее
// конфига).
func (s *Server) routerMode() string {
	s.router.mu.Lock()
	defer s.router.mu.Unlock()
	return s.router.mode
}

// setRouterMode переключает режим auto | local_only на лету.
func (s *Server) setRouterMode(mode string) {
	s.router.mu.Lock()
	defer s.router.mu.Unlock()
	s.router.mode = mode
}

// currentCloudModel возвращает действующую облачную модель роутера
// (runtime-выбор из блока «Облачные модели» важнее конфига).
func (s *Server) currentCloudModel() string {
	s.router.mu.Lock()
	defer s.router.mu.Unlock()
	if s.router.cloudModel != "" {
		return s.router.cloudModel
	}
	return s.cfg.CloudModel
}

// setRouterCloudModel переключает облачную модель на лету и сбрасывает кэш
// пробы доступности: у другой модели другой endpoint провайдера.
func (s *Server) setRouterCloudModel(model string) {
	s.router.mu.Lock()
	defer s.router.mu.Unlock()
	s.router.cloudModel = model
	s.router.probeAt = time.Time{}
	s.router.probeErr = nil
}

// routerOffline возвращает последнее известное состояние офлайна.
func (s *Server) routerOffline() bool {
	s.router.mu.Lock()
	defer s.router.mu.Unlock()
	return s.router.offline
}

// setRouterOffline фиксирует состояние офлайна (для бейджа UI).
func (s *Server) setRouterOffline(v bool) {
	s.router.mu.Lock()
	defer s.router.mu.Unlock()
	s.router.offline = v
}

// routerLast возвращает итог последней маршрутизации.
func (s *Server) routerLast() (routerInfo, bool) {
	s.router.mu.Lock()
	defer s.router.mu.Unlock()
	return s.router.last, s.router.hasLast
}

// setRouterLast сохраняет итог последней маршрутизации.
func (s *Server) setRouterLast(info routerInfo) {
	s.router.mu.Lock()
	defer s.router.mu.Unlock()
	s.router.last = info
	s.router.hasLast = true
}

// handleRouterStatus — GET /api/router/status: состояние для бейджа UI.
// Офлайн проверяется живьём (с кэшем 10 с): пользователь должен явно
// видеть, когда работает только локальный режим.
func (s *Server) handleRouterStatus(w http.ResponseWriter, r *http.Request) {
	offline := false
	if s.cfg.Router && s.cloud != nil {
		offline = !s.cloudAvailable(r.Context())
		s.setRouterOffline(offline)
	}
	writeJSON(w, map[string]any{
		"enabled":     s.cfg.Router,
		"mode":        s.routerMode(),
		"offline":     offline,
		"cloud_url":   s.cfg.CloudProxyURL,
		"cloud_model": s.currentCloudModel(),
		"long_ctx":    s.cfg.RouterLongCtx,
	})
}

// handleRouterLast — GET /api/router/last: итог последней маршрутизации.
func (s *Server) handleRouterLast(w http.ResponseWriter, r *http.Request) {
	info, ok := s.routerLast()
	if !ok {
		writeJSON(w, map[string]any{"empty": true})
		return
	}
	writeJSON(w, info)
}

// handleRouterMode — POST /api/router/mode {"mode":"auto"|"local_only"}:
// переключение режима на лету (кнопки UI).
func (s *Server) handleRouterMode(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Mode string `json:"mode"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	switch req.Mode {
	case "auto", "local_only":
	default:
		http.Error(w, `mode must be auto or local_only`, http.StatusBadRequest)
		return
	}
	s.setRouterMode(req.Mode)
	log.Printf("router: режим переключён на %q", req.Mode)
	s.handleRouterStatus(w, r)
}

// handleRouterCloudModel — POST /api/router/cloud-model {"model":"..."}:
// выбор облачной модели роутера на лету (клики в блоке «Облачные модели»).
// На неё уходят прямой облачный маршрут классификатора и эскалации
// (провал проверки, ошибка, таймаут локальной модели). Разрешены модель
// прокси из конфига, резервная и модели extra-провайдера; локальные чат-
// модели переключаются только через POST /api/model (блок «Локальная
// модель»).
func (s *Server) handleRouterCloudModel(w http.ResponseWriter, r *http.Request) {
	if !s.cfg.Router || s.cloud == nil {
		http.Error(w, "router disabled", http.StatusConflict)
		return
	}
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
	// Валидация: модель из живого списка внешнего провайдера (s.extraModels —
	// наполняется refreshModels из /models провайдера), прокси-модель или
	// резерв. isExtra по modelRoute может быть пуст сразу после старта, пока
	// списки не обновлены, поэтому проверяем и сам список.
	valid := req.Model == s.cfg.CloudModel || req.Model == s.reserveModel || s.isExtra(req.Model)
	if !valid {
		s.mu.Lock()
		for _, m := range s.extraModels {
			if m == req.Model {
				valid = true
				break
			}
		}
		s.mu.Unlock()
	}
	if !valid {
		http.Error(w, "модель не относится к облачным (прокси, резерв или внешний провайдер)", http.StatusBadRequest)
		return
	}
	s.setRouterCloudModel(req.Model)
	log.Printf("router: облачная модель переключена на %q", req.Model)
	s.handleRouterStatus(w, r)
}

// benchQuery — контрольный вопрос бенчмарка/блоба «Проверка роутера»:
// по одному на категорию сложности (простой — локальный маршрут, средний —
// локальный, сложный — облако/гибрид).
type benchQuery struct {
	ID    int    `json:"id"`
	Level string `json:"level"`
	Query string `json:"query"`
}

// Вопросы зашиты в бинарник: единый источник для блоба в UI и бенчмарка
// cmd/router-bench (файл testdata/router_queries.json удалён).
//
//go:embed router_queries.json
var routerQueriesData []byte

// handleRouterQueries — GET /api/router/queries: список контрольных
// вопросов роутера (источник блоба «Проверка роутера» и бенчмарка).
func (s *Server) handleRouterQueries(w http.ResponseWriter, r *http.Request) {
	var queries []benchQuery
	if err := json.Unmarshal(routerQueriesData, &queries); err != nil {
		http.Error(w, "router queries: "+err.Error(), http.StatusInternalServerError)
		return
	}
	writeJSON(w, map[string]any{"queries": queries})
}
