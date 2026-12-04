package server

import (
	"errors"
	"strings"
	"testing"
)

// TestIsTransient — ретраям подлежат только временные сбои: 429, таймауты
// и обрывы; ответы API с кодом 400/500 — нет.
func TestIsTransient(t *testing.T) {
	cases := []struct {
		err  error
		want bool
	}{
		{nil, false},
		{errors.New("embeddings 429: Too many requests per minute"), true},
		{errors.New("API error 429"), true},
		{errors.New("rate limit exceeded"), true},
		{errors.New("Post https://x: read tcp: i/o timeout"), true},
		{errors.New("read: operation timed out"), true},
		{errors.New("connection reset by peer"), true},
		{errors.New("unexpected EOF"), true},
		{errors.New("API error 400: bad request"), false},
		{errors.New("API error 500: internal"), false},
	}
	for _, c := range cases {
		if got := isTransient(c.err); got != c.want {
			t.Errorf("isTransient(%v) = %v, want %v", c.err, got, c.want)
		}
	}
}

// TestValidateAnalyzeCases — пакет «продолжения» принимает только известные
// вопросы и ключи вариантов.
func TestValidateAnalyzeCases(t *testing.T) {
	ok := []analyzeCase{
		{Question: 0, Variant: "vector"},
		{Question: len(ragQuiz) - 1, Variant: "rewrite"},
	}
	if err := validateAnalyzeCases(ok); err != nil {
		t.Fatalf("корректный пакет отклонён: %v", err)
	}
	bad := [][]analyzeCase{
		{{Question: -1, Variant: "vector"}},
		{{Question: len(ragQuiz), Variant: "vector"}},
		{{Question: 0, Variant: "unknown"}},
	}
	for _, cases := range bad {
		if err := validateAnalyzeCases(cases); err == nil {
			t.Errorf("некорректный пакет принят: %+v", cases)
		}
	}
}

// TestAnalyzeConclusion — итоговый вывод называет попадание нужного чанка
// по вариантам, самый чистый контекст и победителя chunking.
func TestAnalyzeConclusion(t *testing.T) {
	s := analyzeSummary{
		TargetHits: map[string]int{"vector": 12, "vector_rerank": 9, "vector_lex": 8, "rewrite": 13},
		Garbage:    map[string]int{"vector": 26, "vector_rerank": 17, "vector_lex": 21, "rewrite": 32},
		Correct:    map[string]int{"vector": 6, "vector_rerank": 3, "vector_lex": 6, "rewrite": 10},
		Runs:       map[string]int{"vector": 20, "vector_rerank": 20, "vector_lex": 20, "rewrite": 20},
		ByStrategy: map[string]int{"structure": 10, "fixed": 15},
		Winner:     "fixed",
		TotalRuns:  80,
	}
	out := analyzeConclusion(s)
	for _, want := range []string{
		"80 запусков",
		"Нужный чанк попал",
		"13 из 20",
		"вектор + реранк",
		"17",
		"structure — 10",
		"fixed — 15",
		"победитель: fixed",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("вывод не содержит %q:\n%s", want, out)
		}
	}
	if strings.Contains(out, "ошибок:") {
		t.Errorf("при нуле ошибок вывод не должен упоминать ошибки:\n%s", out)
	}
}

// TestBuildSummary — сводка суммирует ячейки обеих таблиц: число верных
// ответов, попадание чанка, мусор, ошибки и победителя стратегии.
func TestBuildSummary(t *testing.T) {
	tables := []analyzeTable{
		{Strategy: "structure", Chunks: 77, Cells: []analyzeCell{
			{Variant: "vector", Correct: true, TargetHit: true, Garbage: 1},
			{Variant: "vector", Correct: false, TargetHit: false, Garbage: 2, Err: "поиск: 429"},
			{Variant: "vector_rerank", Correct: true, TargetHit: true},
		}},
		{Strategy: "fixed", Chunks: 56, Cells: []analyzeCell{
			{Variant: "vector", Correct: true, TargetHit: true},
			{Variant: "vector_rerank", Correct: true, TargetHit: true, Garbage: 1},
		}},
	}
	s := buildSummary(tables)
	if s.TotalRuns != 5 {
		t.Errorf("TotalRuns = %d, want 5", s.TotalRuns)
	}
	if s.Runs["vector"] != 3 || s.Runs["vector_rerank"] != 2 {
		t.Errorf("Runs = %v, want vector:3 vector_rerank:2", s.Runs)
	}
	if s.Correct["vector"] != 2 {
		t.Errorf("Correct[vector] = %d, want 2", s.Correct["vector"])
	}
	if s.TargetHits["vector"] != 2 {
		t.Errorf("TargetHits[vector] = %d, want 2", s.TargetHits["vector"])
	}
	if s.Garbage["vector"] != 3 {
		t.Errorf("Garbage[vector] = %d, want 3", s.Garbage["vector"])
	}
	if s.Errors != 1 {
		t.Errorf("Errors = %d, want 1", s.Errors)
	}
	if s.ByStrategy["structure"] != 2 || s.ByStrategy["fixed"] != 2 {
		t.Errorf("ByStrategy = %v, want structure:2 fixed:2", s.ByStrategy)
	}
	if s.Winner != "ничья" {
		t.Errorf("Winner = %q, want ничья", s.Winner)
	}
	if !strings.Contains(s.Conclusion, "5 запусков") || !strings.Contains(s.Conclusion, "ошибок: 1") {
		t.Errorf("вывод не отражает запуски/ошибки:\n%s", s.Conclusion)
	}
}

// TestBuildSummaryOneStrategy — при прогоне только одной стратегии
// победителя не называют: сравнение нечестное.
func TestBuildSummaryOneStrategy(t *testing.T) {
	s := buildSummary([]analyzeTable{
		{Strategy: "structure", Cells: []analyzeCell{{Variant: "vector", Correct: true}}},
	})
	if !strings.HasPrefix(s.Winner, "нет данных") {
		t.Errorf("Winner = %q, want пометку об отсутствии данных", s.Winner)
	}
	if !strings.Contains(s.Conclusion, "нет данных") {
		t.Errorf("вывод должен объяснить отсутствие сравнения:\n%s", s.Conclusion)
	}
}
