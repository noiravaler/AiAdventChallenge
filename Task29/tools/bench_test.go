package tools

// Тесты инструмента benchmark_model (Task26, вариант А): определение
// появляется при установленном обработчике, Execute вызывает его и отдаёт
// результат, разбор аргументов поддерживает строку и объект.

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

func TestBenchmarkToolHiddenWithoutHandler(t *testing.T) {
	SetBenchRun(nil)
	for _, d := range All() {
		if d.Function.Name == "benchmark_model" {
			t.Fatal("benchmark_model must be hidden while no handler is installed")
		}
	}
	if _, _, _, _, err := Execute(context.Background(), "benchmark_model", json.RawMessage(`{}`)); err == nil {
		t.Fatal("expected an error without handler")
	}
}

func TestBenchmarkToolInstalled(t *testing.T) {
	SetBenchRun(func(_ context.Context, suites []string) (string, error) {
		return `{"suites":["` + strings.Join(suites, `","`) + `"],"avg_eval_rate":37.5}`, nil
	})
	t.Cleanup(func() { SetBenchRun(nil) })

	found := false
	for _, d := range All() {
		if d.Function.Name == "benchmark_model" {
			found = true
		}
	}
	if !found {
		t.Fatal("benchmark_model must be listed after SetBenchRun")
	}

	res, _, _, _, err := Execute(context.Background(), "benchmark_model",
		json.RawMessage(`{"suites":"speed,cold_warm"}`))
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if !strings.Contains(res, `"avg_eval_rate":37.5`) || !strings.Contains(res, "cold_warm") {
		t.Fatalf("unexpected result: %s", res)
	}
}

func TestParseBenchSuites(t *testing.T) {
	cases := []struct {
		raw  string
		want []string
	}{
		{`{"suites":"speed,context"}`, []string{"speed", "context"}},
		{`"models"`, []string{"models"}},
		{`[]`, nil},
		{`{}`, nil},
	}
	for _, c := range cases {
		got := parseBenchSuites(json.RawMessage(c.raw))
		if len(got) != len(c.want) {
			t.Fatalf("parseBenchSuites(%s) = %v, want %v", c.raw, got, c.want)
		}
		for i := range got {
			if got[i] != c.want[i] {
				t.Fatalf("parseBenchSuites(%s) = %v, want %v", c.raw, got, c.want)
			}
		}
	}
}
