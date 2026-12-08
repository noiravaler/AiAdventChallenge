// Package tools implements the function-calling tools exposed to the chat
// model: the current time in a region and a six-sided die roll. It also drives
// the tool-calling loop so callers (web server and CLI) share one
// implementation.
package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"strings"
	"sync"
	"time"

	"ai-chat-go/api"
)

// maxToolRounds bounds how many times the model may call tools in one turn;
// it prevents infinite tool loops.
const maxToolRounds = 6

// RoundFunc executes one chat round (a single API call) for the given
// conversation and returns the accumulated text and any tool calls the model
// requested.
type RoundFunc func(ctx context.Context, conversation []api.Message) (content string, toolCalls []api.ToolCall, err error)

// Definitions returns the OpenAI function tool definitions exposed to the model.
// Инструмент search_index добавляется, только если установлен его обработчик
// (SetIndexSearch): без проиндексированных документов он модели не нужен.
func Definitions() []api.Tool {
	defs := []api.Tool{
		{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "get_current_time",
				Description: "Возвращает текущие дату и время в заданном регионе (IANA-таймзона, например Europe/Moscow).",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"region": map[string]any{
							"type":        "string",
							"description": "Название IANA-таймзоны, например Europe/Moscow, Asia/Tokyo или America/New_York.",
						},
					},
					"required": []string{"region"},
				},
			},
		},
		{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "roll_dice",
				Description: "Бросает шестигранный игральный кубик (d6): случайное целое от 1 до 6, каждое равновероятно. Используй ТОЛЬКО когда нужен именно игральный кубик. Для подбрасывания монеты/жребия инструмент НЕ использовать — просто ответь случайно.",
				Parameters: map[string]any{
					"type":       "object",
					"properties": map[string]any{},
				},
			},
		},
	}
	if indexSearch != nil {
		defs = append(defs, api.Tool{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "search_index",
				Description: "Ищет по локальному индексу документов (RAG): возвращает наиболее релевантные фрагменты текста с указанием файла-источника, раздела и score. Используй, когда вопрос может освещаться в проиндексированных документах (README, заметки, документация).",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"query": map[string]any{
							"type":        "string",
							"description": "Поисковый запрос естественным языком.",
						},
						"k": map[string]any{
							"type":        "integer",
							"description": "Сколько фрагментов вернуть (по умолчанию 5, максимум 20).",
						},
					},
					"required": []string{"query"},
				},
			},
		})
	}
	if benchInstalled() {
		defs = append(defs, benchDef)
	}
	return defs
}

// extra holds tool definitions received from the MCP server. It is guarded
// by a mutex: the MCP client may swap the list from its background reconnect
// loop while HTTP handlers read it.
var (
	extraMu sync.RWMutex
	extra   []api.Tool
)

// IndexSearchFunc performs a search over the local document index and
// returns the formatted text result for the model. Устанавливается из
// app/main.go: нужны embedder и хранилище индекса (пакет indexer).
type IndexSearchFunc func(ctx context.Context, query string, k int) (string, error)

var indexSearch IndexSearchFunc

// SetIndexSearch installs the search_index handler. nil убирает инструмент
// из списка определений — модель его просто не видит.
func SetIndexSearch(fn IndexSearchFunc) { indexSearch = fn }

// SetExtra replaces the MCP tool definitions exposed via All. Thread-safe.
func SetExtra(list []api.Tool) {
	extraMu.Lock()
	extra = append([]api.Tool(nil), list...)
	extraMu.Unlock()
}

// All returns the local tool definitions plus any MCP tools.
func All() []api.Tool {
	extraMu.RLock()
	defer extraMu.RUnlock()
	return append(Definitions(), extra...)
}

// AllExcept returns all tool definitions (local plus MCP) except the named
// ones. Используется, когда конкретный инструмент нужно скрыть от модели
// для одного запроса: search_index прячется при выключенном RAG, чтобы
// модель не делала самостоятельный поиск параллельно с обычным чатом.
func AllExcept(names ...string) []api.Tool {
	skip := make(map[string]bool, len(names))
	for _, n := range names {
		skip[n] = true
	}
	extraMu.RLock()
	defer extraMu.RUnlock()
	all := append(Definitions(), extra...)
	out := make([]api.Tool, 0, len(all))
	for _, t := range all {
		if !skip[t.Function.Name] {
			out = append(out, t)
		}
	}
	return out
}

// Execute runs a single tool by name with the given JSON arguments. It
// returns the textual result to feed back to the model, a source label
// ("local" or "mcp"), the execution latency in milliseconds and any image
// files produced by the tool as web paths ("/files/<name>"), empty for
// local tools.
func Execute(ctx context.Context, name string, args json.RawMessage) (result string, source string, ms int64, images []string, err error) {
	start := time.Now()
	defer func() { ms = time.Since(start).Milliseconds() }()

	if name == "search_index" {
		res, err := runIndexSearch(ctx, args)
		return res, "local", 0, nil, err
	}

	if name == "benchmark_model" {
		res, err := runBenchmarkTool(ctx, args)
		return res, "local", 0, nil, err
	}

	fn, ok := executors[name]
	if !ok {
		if external != nil {
			res, src, msExt, imgs, extErr := external(ctx, name, args)
			ms = msExt
			return res, src, ms, imgs, extErr
		}
		return "", "local", 0, nil, fmt.Errorf("неизвестный инструмент: %s", name)
	}
	res, err := fn(args)
	return res, "local", 0, nil, err
}

// ExternalFunc executes a tool that has no local implementation, e.g. an MCP
// tool proxied to a remote server. It returns the textual result, a source
// label, the call latency and web paths of any images produced by the tool
// (shown to the user in the chat, never sent to the model).
type ExternalFunc func(ctx context.Context, name string, args json.RawMessage) (result string, source string, ms int64, images []string, err error)

var external ExternalFunc

// SetExternal installs the dispatcher for non-local tools (MCP proxy). nil
// disables the proxy.
func SetExternal(fn ExternalFunc) { external = fn }

var executors = map[string]func(json.RawMessage) (string, error){
	"get_current_time": currentTime,
	"roll_dice":        rollDice,
}

// RunStep is one logged entry of the tool-calling loop, shown as a "Шаг" in
// the "Детали" panel. A model round is described by Text; a tool execution is
// described by Tool, Args (the raw JSON arguments) and Result. Source marks
// where the tool ran ("local" or "mcp"), MS is its latency in milliseconds.
type RunStep struct {
	Text   string   `json:"text"`
	Tool   string   `json:"tool,omitempty"`
	Args   string   `json:"args,omitempty"`
	Result string   `json:"result,omitempty"`
	Source string   `json:"source,omitempty"`
	MS     int64    `json:"ms,omitempty"`
	Images []string `json:"images,omitempty"`
}

// RunLoop drives a tool-calling conversation. Each round asks the model; if it
// requests tools they are executed and their results fed back, until the model
// returns a plain answer or the round budget (maxRounds, <=0 for the default)
// is exhausted. The final text and the ordered list of interaction steps are
// returned; the intermediate tool exchanges are not exposed otherwise
// (использование инструментов видно в панели «Детали», а не в чате).
func RunLoop(ctx context.Context, round RoundFunc, initial []api.Message, maxRounds int) (content string, steps []RunStep, err error) {
	if maxRounds <= 0 {
		maxRounds = maxToolRounds
	}
	conversation := append([]api.Message(nil), initial...)
	for i := 0; ; i++ {
		content, calls, err := round(ctx, conversation)
		if err != nil {
			steps = append(steps, RunStep{Text: fmt.Sprintf("Раунд %d: ошибка обращения к модели", i+1)})
			return content, steps, err
		}
		if len(calls) == 0 {
			steps = append(steps, RunStep{Text: fmt.Sprintf("Раунд %d: ответ модели получен", i+1)})
			return content, steps, nil
		}
		steps = append(steps, RunStep{Text: fmt.Sprintf("Раунд %d: модель запросила инструменты", i+1)})
		if i >= maxRounds {
			return content, steps, nil
		}
		conversation = append(conversation, api.AssistantToolCallMessage(calls))
		for _, call := range calls {
			result, source, ms, imgs, rerr := Execute(ctx, call.Function.Name, json.RawMessage(call.Function.Arguments))
			if rerr != nil {
				result = "ошибка: " + rerr.Error()
			}
			step := RunStep{
				Tool:   call.Function.Name,
				Args:   call.Function.Arguments,
				Result: result,
				Source: source,
				MS:     ms,
				Images: imgs,
			}
			steps = append(steps, step)
			conversation = append(conversation, api.ToolResultMessage(call.ID, result))
		}
	}
}

// currentTime returns the current date and time in the requested IANA timezone.
func currentTime(args json.RawMessage) (string, error) {
	var in struct {
		Region string `json:"region"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return "", fmt.Errorf("некорректные аргументы: %w", err)
	}
	region := strings.TrimSpace(in.Region)
	if region == "" {
		return "", fmt.Errorf("не указан регион")
	}
	loc, err := time.LoadLocation(region)
	if err != nil {
		return "", fmt.Errorf("неизвестный регион/таймзона: %s", region)
	}
	return fmt.Sprintf("%s (%s)", time.Now().In(loc).Format(time.RFC3339), loc), nil
}

// rollDice returns a uniformly random integer from 1 to 6.
func rollDice(_ json.RawMessage) (string, error) {
	return fmt.Sprintf("%d", rand.IntN(6)+1), nil
}

// runIndexSearch parses the search_index arguments and delegates to the
// installed handler. Если обработчик не установлен, инструмент не должен был
// попасть к модели — возвращаем понятную ошибку.
func runIndexSearch(ctx context.Context, args json.RawMessage) (string, error) {
	if indexSearch == nil {
		return "", fmt.Errorf("индекс документов недоступен: пайплайн индексации не сконфигурирован")
	}
	var in struct {
		Query string `json:"query"`
		K     int    `json:"k"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return "", fmt.Errorf("некорректные аргументы: %w", err)
	}
	in.Query = strings.TrimSpace(in.Query)
	if in.Query == "" {
		return "", fmt.Errorf("не указан поисковый запрос (query)")
	}
	if in.K < 1 {
		in.K = 5
	}
	if in.K > 20 {
		in.K = 20
	}
	return indexSearch(ctx, in.Query, in.K)
}
