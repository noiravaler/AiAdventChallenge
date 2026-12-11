// Package config loads chat settings from environment variables and a .env file.
package config

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"ai-chat-go/indexer"
)

const (
	DefaultBaseURL = "https://api.openai.com/v1"
	DefaultModel   = "gpt-4o-mini"
	DefaultTimeout = 5 * time.Minute

	// DefaultEmbedModel is the embeddings model available on the GPUStack
	// endpoint (dimension 4096; see indexer).
	DefaultEmbedModel = "qwen3-vl-embedding-8b"

	// DefaultRerankModel is the reranker model on the same endpoint
	// (/v1/rerank, second search stage).
	DefaultRerankModel = "qwen3-reranker-4b"

	// DefaultPolzaBaseURL is the external provider for reserved embedding
	// models (qwen/qwen3-embedding-4b, baai/bge-m3). OpenAI-compatible
	// /embeddings endpoint; the chat endpoint rejects embedding models.
	DefaultPolzaBaseURL = "https://polza.ai/api/v1"

	// DefaultReserveBaseURL is the fallback provider used by the [reserve]
	// model: an external OpenAI-compatible endpoint independent of the main
	// GPUStack API (OpenCode Zen).
	DefaultReserveBaseURL = "https://opencode.ai/zen/v1"
	// DefaultReserveModel is the free model of the reserve provider.
	DefaultReserveModel = "glm-5.3-flash-free"
)

// DefaultReservedEmbedModels are external embedding alternatives shown in the
// settings block under the current model. They are served by Polza (see
// DefaultPolzaBaseURL), not by the main GPUStack endpoint.
var DefaultReservedEmbedModels = []string{
	"qwen/qwen3-embedding-4b",
	"baai/bge-m3",
}

// DefaultModels is the chat model list used when AI_MODELS is not set.
var DefaultModels = []string{
	"glm-5.3-flash",
	"default-chat",
	"default-coding",
	"default-pr-review",
	"gpt-4o",
	"qwen3.8-27b",
	"deepseek-v4-flash",
	"deepseek-v4.1-flash",
}

// MCPServer describes one remote MCP endpoint in the chat configuration.
type MCPServer struct {
	Slug string // латинский идентификатор (префикс имён инструментов, API)
	Name string // отображаемое название в UI
	URL  string // endpoint (Streamable HTTP)
}

// DefaultMCPServers is the MCP server list used when AI_MCP_URLS is not set.
var DefaultMCPServers = []MCPServer{
	{Slug: "dubai", Name: "Dubai Grocery Prices", URL: "https://prices.brainy.ae/mcp"},
	// Локальные серверы: mcpboot сам их поднимает при старте приложения.
	{Slug: "orbit", Name: "Orbit MCP", URL: "http://127.0.0.1:5199/mcp"},   // Task17_MCP
	{Slug: "affirm", Name: "Affirm MCP", URL: "http://127.0.0.1:5200/mcp"}, // Task20_MCP
}

// knownMCPServerNames maps slugs to display names for user-supplied lists.
var knownMCPServerNames = map[string]string{
	"dubai":  "Dubai Grocery Prices",
	"orbit":  "Orbit MCP",
	"affirm": "Affirm MCP",
}

// Config holds all settings needed to talk to an OpenAI-compatible API.
type Config struct {
	APIKey        string
	BaseURL       string
	Model         string
	System        string
	Timeout       time.Duration
	MaxTokens     int
	Temperature   float64 // AI_TEMPERATURE — sampling temperature (0 — воспроизводимые RAG-ответы)
	Models        []string

	// Reserve is an independent fallback provider bypassing the main API: when
	// the main provider is unavailable, the chat can switch to it.
	ReserveBaseURL string
	ReserveAPIKey  string
	ReserveModel   string

	// Router is the Task30 dual-model router: the app runs both the local
	// model and a cloud model and decides itself which one to use. The rule
	// lives in code (classifier), never in a prompt. Local answers are
	// validated by an LLM judge and escalated to the cloud when they fail.
	Router        bool   // AI_ROUTER — включён по умолчанию
	RouterMode    string // AI_ROUTER_MODE — auto | local_only
	CloudProxyURL string // AI_CLOUD_PROXY_URL — endpoint своего прокси (ключ облака не в клиенте)
	CloudToken    string // AI_PROXY_TOKEN — токен авторизации на прокси
	CloudModel    string // AI_CLOUD_MODEL — модель облака
	RouterLongCtx int    // AI_ROUTER_LONG_CTX — порог длинного контекста (токены)

	// Extra is a second visible provider whose models are shown in the model
	// list next to the main (local) one: Task26 runs the local Ollama as the
	// main endpoint and keeps the corporate GPUStack reachable from the same
	// sidebar. Selecting an extra model switches the endpoint for that chat.
	ExtraBaseURL string   // AI_EXTRA_BASE_URL — пусто = провайдер не показывается
	ExtraAPIKey  string   // AI_EXTRA_API_KEY (0 → AI_API_KEY)
	ExtraLabel   string   // AI_EXTRA_LABEL — подпись в списке (по умолчанию gpustack)
	ExtraModels  []string // AI_EXTRA_MODELS — фолбэк-список, если /models недоступен

	// MCPServers is the list of remote MCP endpoints (empty = MCP disabled).
	MCPServers []MCPServer
	// MCPTimeout bounds a single MCP tool call (and the session handshake).
	MCPTimeout time.Duration

	// MCPAutostart enables booting local MCP servers at chat startup: if an
	// endpoint does not answer, the app spawns it from its directory. Only the
	// "orbit" slug (Task17_MCP) and the "affirm" slug (Task20_MCP) are
	// supported; orbit in turn boots the Astrologer-API engine itself.
	// По умолчанию выключен: локальные серверы поднимаются кнопкой «поднять»
	// из UI (блок «MCP»), а не при старте приложения.
	MCPAutostart    bool
	MCPDir          string        // каталог Task17_MCP (автодетект рядом с приложением)
	MCPBin          string        // готовый бинарник; пусто → go run ./app
	MCPStartTimeout time.Duration // сколько ждать готовности сервера
	MCPLog          string        // файл логов сервера (относительные пути — внутри MCPDir)

	// Affirm (Task20_MCP) имеет собственные каталог, бинарник и лог: параметры
	// независимы от orbit, чтобы серверы можно было поднимать по отдельности.
	MCPAffirmDir string // каталог Task20_MCP (автодетект рядом с приложением)
	MCPAffirmBin string // готовый бинарник; пусто → go run ./app
	MCPAffirmLog string // файл логов сервера (относительные пути — внутри MCPAffirmDir)

	// Scheduler runs scheduled agent jobs in the background (a ticker
	// goroutine inside this process): jobs fire only while the app is up,
	// missed runs are skipped. Jobs persist to the SQLite database
	// SchedulerDB.
	Scheduler   bool
	SchedulerDB string

	// Сценарии истории чата: снимок текущего диалога сохраняется в файл,
	// запуск сценария очищает историю и подставляет сохранённую.
	ScenarioDir string // AI_SCENARIOS_DIR — каталог сценариев

	// Индексация документов (пакет indexer): chunking → эмбеддинги →
	// хранилище (SQLite/JSON) → поиск. Эмбеддинги идут через тот же
	// OpenAI-совместимый endpoint (/embeddings), что и чат.
	EmbedModel        string // AI_EMBED_MODEL — модель эмбеддингов
	EmbedBaseURL      string // AI_EMBED_BASE_URL — endpoint эмбеддингов (0 → BaseURL)
	EmbedBatch        int    // AI_EMBED_BATCH — размер батча /embeddings (0 → 32); меньше — для провайдеров с лимитами
	PolzaBaseURL      string // AI_POLZA_BASE_URL — endpoint reserved-моделей (Polza)
	PolzaAPIKey       string // POLZA_API_KEY / AI_POLZA_API_KEY — ключ Polza
	IndexDB           string // AI_INDEX_DB — файл хранилища индекса
	IndexStore        string // AI_INDEX_STORE — sqlite | json
	IndexStrategy     string // AI_INDEX_STRATEGY — fixed | structure
	IndexChunkSize    int    // AI_INDEX_CHUNK_SIZE — размер окна (fixed)
	IndexChunkOverlap int    // AI_INDEX_CHUNK_OVERLAP — перекрытие (fixed)
	IndexTopK         int    // AI_INDEX_TOPK — сколько фрагментов возвращает поиск
	IndexDocs         string // AI_INDEX_DOCS — папка документов, единственный источник индексации

	// RAG-ответы: автопоиск релевантных чанков по вопросу пользователя и
	// дополнение вопроса контекстом перед запросом к модели (вопрос →
	// поиск в индексе → объединение → LLM). История чата хранит чистый
	// вопрос — дополненная копия живёт только в текущем запросе.
	Rag         bool    // AI_RAG — включить автоподмешивание контекста в чат
	RagTopK     int     // AI_RAG_TOPK — сколько чанков доставать (0 → IndexTopK)
	RagMinScore float64 // AI_RAG_MIN_SCORE — порог cosine-релевантности чанка
	RagMaxChars int     // AI_RAG_MAX_CHARS — бюджет контекста в символах
	// HistMaxTokens — бюджет истории чата в оценке токенов (EstimateTokens,
	// len/4): старые реплики выбрасываются с головы, вопрос и системное
	// сообщение сохраняются. Стратегия «уместиться в контекст» из Task12.
	HistMaxTokens int // AI_HIST_MAX_TOKENS (0 — без окна)

	// Второй этап поиска — реранкер (отдельная модель). Первая ступень
	// (гибрид вектор+лексика) достаёт RagTopKBefore кандидатов, реранкер
	// переприсваивает score по паре «запрос-документ», после порога
	// RerankMinScore остаётся RagTopKAfter чанков. Ошибка реранкера
	// деградирует к порядку первой ступени — RAG не должен ломать ответы.
	Rerank         bool    // AI_RERANK — включить второй этап (реранкер-модель)
	RerankModel    string  // AI_RERANK_MODEL — модель /v1/rerank
	RerankMinScore float64 // AI_RERANK_MIN_SCORE — порог отсечения по relevance_score
	RagTopKBefore  int     // AI_RAG_TOPK_BEFORE — топ-K до реранкинга (recall)
	RagTopKAfter   int     // AI_RAG_TOPK_AFTER — топ-K после (0 → RagTopK/IndexTopK)

	// Переформулировка запроса: перед поиском чат-модель переписывает вопрос
	// пользователя в поисковый запрос (RequeryModel, 0 → основная модель).
	// Ошибка рерайта деградирует к исходному вопросу.
	Rewrite      bool   // AI_REWRITE — переписывать вопрос в поисковый запрос
	RewriteModel string // AI_REWRITE_MODEL — модель рерайта (0 → основная)

	// RewriteHistory — сколько последних реплик диалога уходит модели перед
	// поиском, чтобы восстановить полный самостоятельный вопрос из
	// неполного («а как это настроить?»). 0 — выключено; перекрывается
	// ползунком UI (поле "history" запроса чата).
	RewriteHistory int
}

// Load reads .env (if present) and then the environment variables.
func Load() (Config, error) {
	if err := loadDotEnv(".env"); err != nil {
		return Config{}, fmt.Errorf("read .env: %w", err)
	}

	cfg := Config{
		APIKey:  strings.TrimSpace(os.Getenv("AI_API_KEY")),
		BaseURL: strings.TrimRight(strings.TrimSpace(envOr("AI_BASE_URL", DefaultBaseURL)), "/"),
		Model:   strings.TrimSpace(envOr("AI_MODEL", DefaultModel)),
		System:  strings.TrimSpace(os.Getenv("AI_SYSTEM")),
		Timeout: DefaultTimeout,
	}

	if v := strings.TrimSpace(os.Getenv("AI_TIMEOUT")); v != "" {
		d, err := time.ParseDuration(v)
		if err != nil {
			return Config{}, fmt.Errorf("AI_TIMEOUT: %w", err)
		}
		if d <= 0 {
			return Config{}, errors.New("AI_TIMEOUT must be positive")
		}
		cfg.Timeout = d
	}

	if v := strings.TrimSpace(os.Getenv("AI_MAX_TOKENS")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 0 {
			return Config{}, errors.New("AI_MAX_TOKENS must be a non-negative integer")
		}
		cfg.MaxTokens = n
	}

	// Температура сэмплинга: 0, а не дефолт провайдера (~0.7): при высокой
	// температуре RAG-ответы нестабильно выбирают факты из контекста
	// (заполняемость ответа меняется от прогона к прогону при одинаковых
	// чанках), при 0 перечисление фактов воспроизводимо.
	// 0, а не 0.2: при 0.2 модель от прогона к прогону варьировала набор
	// фактов в ответе (и формулировки condense-запросов) — строгий судья
	// проверок периодически не находил обязательный факт, хотя retrieval
	// приносил все чанки. При 0 состав ответа воспроизводим: 6/6 проверок
	// блоба стабильно зелёные. Комментарий выше относится к истории.
	cfg.Temperature = 0
	if v := strings.TrimSpace(os.Getenv("AI_TEMPERATURE")); v != "" {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil || f < 0 || f > 2 {
			return Config{}, errors.New("AI_TEMPERATURE must be a float in [0..2]")
		}
		cfg.Temperature = f
	}

	cfg.Models = parseModelList(envOr("AI_MODELS", strings.Join(DefaultModels, ",")))
	if len(cfg.Models) == 0 {
		cfg.Models = append([]string(nil), DefaultModels...)
	}

	// Reserve provider (active when both a URL and a key are configured).
	cfg.ReserveBaseURL = strings.TrimRight(strings.TrimSpace(envOr("AI_RESERVE_BASE_URL", DefaultReserveBaseURL)), "/")
	cfg.ReserveAPIKey = strings.TrimSpace(os.Getenv("AI_RESERVE_API_KEY"))
	cfg.ReserveModel = strings.TrimSpace(envOr("AI_RESERVE_MODEL", DefaultReserveModel))
	if cfg.ReserveModel == "" {
		cfg.ReserveModel = DefaultReserveModel
	}

	// Task30: two-model router (local Ollama + cloud behind own proxy).
	cfg.Router = envBool("AI_ROUTER", true)
	cfg.RouterMode = strings.TrimSpace(envOr("AI_ROUTER_MODE", "auto"))
	switch cfg.RouterMode {
	case "auto", "local_only":
	default:
		return Config{}, errors.New("AI_ROUTER_MODE must be auto or local_only")
	}
	cfg.CloudProxyURL = strings.TrimRight(strings.TrimSpace(envOr("AI_CLOUD_PROXY_URL", "http://127.0.0.1:5191/v1")), "/")
	cfg.CloudToken = strings.TrimSpace(os.Getenv("AI_PROXY_TOKEN"))
	cfg.CloudModel = strings.TrimSpace(envOr("AI_CLOUD_MODEL", "deepseek-flash"))
	cfg.RouterLongCtx = 3000
	if v := strings.TrimSpace(os.Getenv("AI_ROUTER_LONG_CTX")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n <= 0 {
			return Config{}, errors.New("AI_ROUTER_LONG_CTX must be a positive integer (tokens)")
		}
		cfg.RouterLongCtx = n
	}

	// Extra provider (GPUStack рядом с локальной Ollama): его модели видны
	// в списке сайдбара вместе с локальными; пустой URL — провайдер скрыт.
	cfg.ExtraBaseURL = strings.TrimRight(strings.TrimSpace(os.Getenv("AI_EXTRA_BASE_URL")), "/")
	cfg.ExtraAPIKey = strings.TrimSpace(os.Getenv("AI_EXTRA_API_KEY"))
	if cfg.ExtraAPIKey == "" {
		cfg.ExtraAPIKey = cfg.APIKey
	}
	cfg.ExtraLabel = strings.TrimSpace(envOr("AI_EXTRA_LABEL", "gpustack"))
	cfg.ExtraModels = parseModelList(os.Getenv("AI_EXTRA_MODELS"))

	// Remote MCP servers (optional; empty disables MCP integration).
	// Format: comma-separated slug=URL pairs, e.g.
	//   AI_MCP_URLS="dubai=https://prices.brainy.ae/mcp,orbit=http://127.0.0.1:5199/mcp"
	cfg.MCPServers = parseMCPServers(os.Getenv("AI_MCP_URLS"))

	// Per-call MCP timeout (default 30s): a hanging or unreachable server must
	// not stall the chat for the whole request timeout.
	cfg.MCPTimeout = 30 * time.Second
	if v := strings.TrimSpace(os.Getenv("AI_MCP_TIMEOUT")); v != "" {
		d, err := time.ParseDuration(v)
		if err != nil || d <= 0 {
			return Config{}, errors.New("AI_MCP_TIMEOUT must be a positive duration, e.g. 30s")
		}
		cfg.MCPTimeout = d
	}

	// Local MCP autostart (see mcpboot): по умолчанию выключен — локальные
	// серверы поднимаются из UI (кнопка «поднять» в блоке «MCP»);
	// AI_MCP_AUTOSTART=1 возвращает автозапуск при старте приложения.
	cfg.MCPAutostart = envBool("AI_MCP_AUTOSTART", false)
	cfg.MCPDir = envOr("AI_MCP_DIR", detectMCPDir("Task17_MCP"))
	cfg.MCPBin = strings.TrimSpace(os.Getenv("AI_MCP_BIN"))
	cfg.MCPStartTimeout = 90 * time.Second
	if v := strings.TrimSpace(os.Getenv("AI_MCP_START_TIMEOUT")); v != "" {
		d, err := time.ParseDuration(v)
		if err != nil || d <= 0 {
			return Config{}, errors.New("AI_MCP_START_TIMEOUT must be a positive duration, e.g. 90s")
		}
		cfg.MCPStartTimeout = d
	}
	cfg.MCPLog = envOr("AI_MCP_LOG", "bin/orbit-mcp.log")

	// Affirm MCP (Task20_MCP): отдельные каталог/бинарник/лог, тот же таймаут
	// старта, что и у orbit.
	cfg.MCPAffirmDir = envOr("AI_MCP_AFFIRM_DIR", detectMCPDir("Task20_MCP"))
	cfg.MCPAffirmBin = strings.TrimSpace(os.Getenv("AI_MCP_AFFIRM_BIN"))
	cfg.MCPAffirmLog = envOr("AI_MCP_AFFIRM_LOG", "bin/affirm-mcp.log")

	// Background scheduler (see package scheduler): disable with
	// AI_SCHEDULER=0. Jobs persist to the SQLite database AI_SCHEDULER_DB.
	cfg.Scheduler = envBool("AI_SCHEDULER", true)
	cfg.SchedulerDB = envOr("AI_SCHEDULER_DB", "scheduler.db")
	cfg.ScenarioDir = envOr("AI_SCENARIOS_DIR", "scenarios")

	// Индексация документов (пакет indexer): эмбеддинги — тот же endpoint,
	// что и чат, модель по умолчанию — доступная на GPUStack embedding-модель.
	cfg.EmbedModel = envOr("AI_EMBED_MODEL", DefaultEmbedModel)
	cfg.EmbedBaseURL = strings.TrimRight(strings.TrimSpace(envOr("AI_EMBED_BASE_URL", cfg.BaseURL)), "/")
	if n, err := strconv.Atoi(strings.TrimSpace(os.Getenv("AI_EMBED_BATCH"))); err == nil && n > 0 {
		cfg.EmbedBatch = n
	}
	cfg.PolzaBaseURL = strings.TrimRight(strings.TrimSpace(envOr("AI_POLZA_BASE_URL", DefaultPolzaBaseURL)), "/")
	cfg.PolzaAPIKey = strings.TrimSpace(envOr("AI_POLZA_API_KEY", os.Getenv("POLZA_API_KEY")))
	cfg.IndexDB = envOr("AI_INDEX_DB", "index.db")
	cfg.IndexStore = envOr("AI_INDEX_STORE", "sqlite")
	cfg.IndexStrategy = envOr("AI_INDEX_STRATEGY", indexer.DefaultStrategy)
	cfg.IndexChunkSize = indexer.DefaultSize
	if v := strings.TrimSpace(os.Getenv("AI_INDEX_CHUNK_SIZE")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 50 {
			return Config{}, errors.New("AI_INDEX_CHUNK_SIZE must be an integer >= 50")
		}
		cfg.IndexChunkSize = n
	}
	cfg.IndexChunkOverlap = indexer.DefaultOverlap
	if v := strings.TrimSpace(os.Getenv("AI_INDEX_CHUNK_OVERLAP")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 0 {
			return Config{}, errors.New("AI_INDEX_CHUNK_OVERLAP must be a non-negative integer")
		}
		cfg.IndexChunkOverlap = n
	}
	cfg.IndexTopK = 5
	if v := strings.TrimSpace(os.Getenv("AI_INDEX_TOPK")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 || n > 50 {
			return Config{}, errors.New("AI_INDEX_TOPK must be an integer in 1..50")
		}
		cfg.IndexTopK = n
	}
	// Индексируются только документы из этой папки (по умолчанию docs):
	// исходники и прочие файлы приложения в индекс не попадают.
	cfg.IndexDocs = envOr("AI_INDEX_DOCS", "docs")

	// RAG-ответы: автопоиск чанков по вопросу и объединение его с контекстом.
	// По умолчанию выключено — чат работает как раньше.
	cfg.Rag = envBool("AI_RAG", false)
	cfg.RagTopK = 0 // 0 → берётся IndexTopK
	if v := strings.TrimSpace(os.Getenv("AI_RAG_TOPK")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 || n > 50 {
			return Config{}, errors.New("AI_RAG_TOPK must be an integer in 1..50")
		}
		cfg.RagTopK = n
	}
	cfg.RagMinScore = 0.35
	if v := strings.TrimSpace(os.Getenv("AI_RAG_MIN_SCORE")); v != "" {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil || f < 0 || f >= 1 {
			return Config{}, errors.New("AI_RAG_MIN_SCORE must be a float in [0..1)")
		}
		cfg.RagMinScore = f
	}
	// 12000, а не 4000: бюджет делится поровну между чанками, и при
	// 10 чанках по 4000 символов доставалось 400 на чанк — ключевые
	// фразы (например, «Ретраи — обезболивающее…» на позиции 653 чанка
	// длиной 760) отрезались, и модель не видела главный факт.
	cfg.RagMaxChars = 12000
	if v := strings.TrimSpace(os.Getenv("AI_RAG_MAX_CHARS")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 200 {
			return Config{}, errors.New("AI_RAG_MAX_CHARS must be an integer >= 200")
		}
		cfg.RagMaxChars = n
	}

	// Окно истории чата: 3000 токенов оценки (~12 КБ текста) хватает на
	// ~15–20 реплик диалога и оставляет запас окна модели под RAG-контекст
	// (12000 символов ≈ 3000–6000 токенов) и ответ. 0 — окно выключено.
	cfg.HistMaxTokens = 3000
	if v := strings.TrimSpace(os.Getenv("AI_HIST_MAX_TOKENS")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 0 {
			return Config{}, errors.New("AI_HIST_MAX_TOKENS must be a non-negative integer")
		}
		cfg.HistMaxTokens = n
	}

	// Второй этап поиска — реранкер: гибридная первая ступень достаёт
	// топ-K до, модель переприсваивает score, порог и топ-K после — финал.
	// По умолчанию выключен: qwen3-reranker-4b на русских документах
	// стабильно ухудшает порядок первой ступени (поднимает чанк с
	// cosine 0.00 и выталкивает правильные с cosine 0.72–0.77 из топ-K —
	// модель отвечает «Не знаю» на вопросы, на которые первая ступень
	// находит точный ответ). Порог по умолчанию 0: даже включённому
	// реранкеру нельзя доверять абсолютные скоры — только порядок.
	cfg.Rerank = envBool("AI_RERANK", false)
	cfg.RerankModel = envOr("AI_RERANK_MODEL", DefaultRerankModel)
	cfg.RerankMinScore = 0
	if v := strings.TrimSpace(os.Getenv("AI_RERANK_MIN_SCORE")); v != "" {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil || f < 0 || f > 1 {
			return Config{}, errors.New("AI_RERANK_MIN_SCORE must be a float in [0..1]")
		}
		cfg.RerankMinScore = f
	}
	// 20, а не 10: чанк с нужным фактом может стоять в RRF на 8–14-м месте
	// (сильный по вектору, без лексических совпадений — например, код-чанк
	// ShouldRetry при запросе про «ретраи»), запас кандидатов спасает его
	// от отсечения на первой ступени. Точное место зависит от формулировки
	// condense-запроса: на смешанном запросе («карантин + зелёный со
	// второго раза») ShouldRetry был 14-м и при воронке 15 едва входил.
	cfg.RagTopKBefore = 20
	if v := strings.TrimSpace(os.Getenv("AI_RAG_TOPK_BEFORE")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 || n > 50 {
			return Config{}, errors.New("AI_RAG_TOPK_BEFORE must be an integer in 1..50")
		}
		cfg.RagTopKBefore = n
	}
	// 15, а не 5 (старый дефолт 0 → RagTopK): на границе топ-K терялись
	// релевантные чанки — код-чанк ShouldRetry на смешанных condense-запросах
	// («карантин» + «зелёный со второго раза») стоял 12–14-м по RRF
	// (7-й векторно, 19-й лексически из-за слабых tf=1 совпадений) и при
	// срезе 12 выпадал из контекста; модели не хватало факта, и ответ был
	// неполным. Бюджет контекста (12000 символов, двухпроходное
	// распределение) позволяет.
	cfg.RagTopKAfter = 15
	if v := strings.TrimSpace(os.Getenv("AI_RAG_TOPK_AFTER")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 || n > 50 {
			return Config{}, errors.New("AI_RAG_TOPK_AFTER must be an integer in 1..50")
		}
		cfg.RagTopKAfter = n
	}

	// Переформулировка запроса: вопрос → поисковый запрос силами чат-модели.
	cfg.Rewrite = envBool("AI_REWRITE", true)
	cfg.RewriteModel = strings.TrimSpace(os.Getenv("AI_REWRITE_MODEL"))

	// Восстановление полного вопроса из истории диалога перед поиском:
	// N последних реплик уходят модели вместе с вопросом (condense) —
	// неполный вопрос («а как это настроить?») превращается в
	// самостоятельный поисковый запрос. 0 — выключено.
	cfg.RewriteHistory = 6
	if v := strings.TrimSpace(os.Getenv("AI_REWRITE_HISTORY")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 0 || n > 50 {
			return Config{}, errors.New("AI_REWRITE_HISTORY must be an integer in 0..50")
		}
		cfg.RewriteHistory = n
	}

	return cfg, nil
}

// detectMCPDir looks for the given server directory next to the app
// (./<name> or ../<name>); an explicit AI_MCP_DIR / AI_MCP_AFFIRM_DIR wins. A
// candidate counts only if it contains go.mod (guards against stray empty
// directories), and the result is resolved to an absolute path so spawned
// processes are independent of the app's working directory.
func detectMCPDir(name string) string {
	for _, cand := range []string{name, filepath.Join("..", name)} {
		if isServerDir(cand) {
			if abs, err := filepath.Abs(cand); err == nil {
				return abs
			}
			return cand
		}
	}
	return ""
}

// isServerDir reports whether dir looks like the MCP server home: it exists
// and contains go.mod (spurious or empty directories are rejected).
func isServerDir(dir string) bool {
	st, err := os.Stat(filepath.Join(dir, "go.mod"))
	return err == nil && !st.IsDir()
}

func envBool(key string, fallback bool) bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(key))) {
	case "0", "off", "false", "no":
		return false
	case "1", "on", "true", "yes":
		return true
	}
	return fallback
}

// parseMCPServers parses a comma-separated list of slug=URL pairs; an empty
// value yields the default server list. Unknown slugs get a capitalised name.
func parseMCPServers(v string) []MCPServer {
	v = strings.TrimSpace(v)
	if v == "" {
		return append([]MCPServer(nil), DefaultMCPServers...)
	}
	var out []MCPServer
	for _, part := range strings.Split(v, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		slug, url, _ := strings.Cut(part, "=")
		slug, url = strings.TrimSpace(slug), strings.TrimRight(strings.TrimSpace(url), "/")
		if slug == "" || url == "" {
			continue
		}
		name := knownMCPServerNames[strings.ToLower(slug)]
		if name == "" {
			name = strings.ToUpper(slug[:1]) + slug[1:]
		}
		out = append(out, MCPServer{Slug: slug, Name: name, URL: url})
	}
	return out
}

// ReserveConfigured reports whether the reserve provider can actually serve
// requests: a key is present (or the endpoint is local and needs none).
func (c Config) ReserveConfigured() bool {
	return c.ReserveAPIKey != "" || isLocalURL(c.ReserveBaseURL)
}

// Validate checks that the configuration can be used for a request.
func (c Config) Validate() error {
	if c.BaseURL == "" {
		return errors.New("base URL is empty")
	}
	if c.Model == "" {
		return errors.New("model is empty")
	}
	if c.Timeout <= 0 {
		return errors.New("timeout must be positive")
	}
	if c.APIKey == "" && !isLocalURL(c.BaseURL) {
		return errors.New("API key is missing: set AI_API_KEY (or point AI_BASE_URL at a local server)")
	}
	return nil
}

func isLocalURL(raw string) bool {
	lower := strings.ToLower(raw)
	for _, marker := range []string{"localhost", "127.0.0.1", "[::1]", "0.0.0.0"} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

func envOr(key, fallback string) string {
	if v, ok := os.LookupEnv(key); ok && v != "" {
		return v
	}
	return fallback
}

// parseModelList splits a comma-separated model list after trimming spaces.
func parseModelList(v string) []string {
	var out []string
	for _, part := range strings.Split(v, ",") {
		if p := strings.TrimSpace(part); p != "" {
			out = append(out, p)
		}
	}
	return out
}

// loadDotEnv reads simple KEY=VALUE lines. Existing environment variables win.
func loadDotEnv(path string) error {
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		line = strings.TrimPrefix(line, "export ")

		key, value, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		key = strings.TrimSpace(key)
		value = strings.TrimSpace(value)
		if len(value) >= 2 {
			if (value[0] == '"' && value[len(value)-1] == '"') ||
				(value[0] == '\'' && value[len(value)-1] == '\'') {
				value = value[1 : len(value)-1]
			}
		}
		if key == "" {
			continue
		}
		if _, exists := os.LookupEnv(key); exists {
			continue
		}
		if err := os.Setenv(key, value); err != nil {
			return err
		}
	}
	return scanner.Err()
}
