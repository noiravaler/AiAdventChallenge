package tools

// Инструмент benchmark_model (Task26, вариант А): агент сам запускает
// бенчмарк локальной LLM и читает измерения (tok/s, память, холодный старт,
// граница контекста). Обработчик устанавливается из app/main.go — как
// SetIndexSearch, потому что движок живёт в пакете server (ollamaRootURL,
// currentModel, доступ к native /api Ollama).

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"

	"ai-chat-go/api"
)

// BenchRunFunc выполняет бенчмарк и возвращает JSON-отчёт для модели.
type BenchRunFunc func(ctx context.Context, suites []string) (string, error)

var (
	benchRunMu sync.Mutex
	benchRun   BenchRunFunc
)

// SetBenchRun installs the benchmark_model handler. nil убирает инструмент
// из списка определений — модель его просто не видит.
func SetBenchRun(fn BenchRunFunc) {
	benchRunMu.Lock()
	benchRun = fn
	benchRunMu.Unlock()
}

func benchInstalled() bool {
	benchRunMu.Lock()
	defer benchRunMu.Unlock()
	return benchRun != nil
}

// benchDef — OpenAI-определение инструмента (добавляется к Definitions,
// когда установлен обработчик).
var benchDef = api.Tool{
	Type: "function",
	Function: api.ToolFunction{
		Name:        "benchmark_model",
		Description: "Запускает бенчмарк локальной LLM (Ollama) и возвращает JSON с измерениями: скорость генерации (tok/s), холодный и тёплый старт, обработка короткого и длинного промпта, граница размера контекста, размер моделей на диске и занятая память. Используй, когда пользователь просит измерить производительность модели, скорость генерации или найти границу контекста.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"suites": map[string]any{
					"type":        "string",
					"description": "Через запятую: speed,cold_warm,prompts,context,models,disk. Пусто или 'all' — полный прогон. Для быстрой проверки скорости достаточно 'speed,cold_warm' (полный context-прогон занимает несколько минут).",
				},
			},
		},
	},
}

// runBenchmarkTool выполняет инструмент benchmark_model: парсит аргументы и
// зовёт установленный обработчик. Результат — строка JSON с метриками.
func runBenchmarkTool(ctx context.Context, args json.RawMessage) (string, error) {
	benchRunMu.Lock()
	fn := benchRun
	benchRunMu.Unlock()
	if fn == nil {
		return "", fmt.Errorf("бенчмарк недоступен: провайдер не является локальной LLM (AI_OLLAMA_URL не настроен)")
	}
	suites := parseBenchSuites(args)
	if len(suites) == 1 && strings.EqualFold(strings.TrimSpace(suites[0]), "all") {
		suites = nil
	}
	return fn(ctx, suites)
}

// parseBenchSuites разбирает аргументы инструмента: {"suites":"speed,context"}
// или просто строку/массив. Пусто — все suite'ы.
func parseBenchSuites(raw json.RawMessage) []string {
	if len(raw) == 0 {
		return nil
	}
	var obj struct {
		Suites string `json:"suites"`
	}
	if err := json.Unmarshal(raw, &obj); err == nil && obj.Suites != "" {
		return strings.Split(obj.Suites, ",")
	}
	var single string
	if err := json.Unmarshal(raw, &single); err == nil && single != "" {
		return strings.Split(single, ",")
	}
	var list []string
	if err := json.Unmarshal(raw, &list); err == nil {
		return list
	}
	return nil
}
