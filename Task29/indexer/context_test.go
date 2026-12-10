package indexer

// Тесты сводки сборки контекста (ContextStats): токены, Fit, выбросы.

import (
	"strings"
	"testing"
)

func hitForContext(id, text string) Hit {
	return hitFor(id, "c.md", "s", text)
}

// Полный контекст без обрезок: Fit=true, токены > 0 и согласованы с байтами.
func TestContextStatsFit(t *testing.T) {
	hits := []Hit{
		hitForContext("a#0", strings.Repeat("а", 300)),
		hitForContext("b#0", strings.Repeat("б", 300)),
	}
	_, stats := AugmentedQuestionStats("q", hits, 4000)
	if !stats.Fit {
		t.Fatalf("контекст должен уместиться: %+v", stats)
	}
	if stats.Requested != 2 || stats.Chunks != 2 || stats.Dropped != 0 || stats.Clipped != 0 {
		t.Fatalf("счётчики чанков: %+v", stats)
	}
	if stats.ContextChars != 600 {
		t.Fatalf("context_chars=%d, хотели 600", stats.ContextChars)
	}
	// Кириллица: 2 байта/символ → ~0.5 токена на символ; заголовки
	// источников добавляют немного сверху.
	if stats.ContextTokens <= 0 || stats.ContextTokens > ContextTokens(stats.ContextChars*2)+30 {
		t.Fatalf("оценка токенов не согласована: tokens=%d chars=%d", stats.ContextTokens, stats.ContextChars)
	}
}

// Переполненный бюджет: слабейший чанк выбрасывается, огрызков не остаётся.
func TestContextStatsDropWeak(t *testing.T) {
	hits := []Hit{
		hitForContext("a#0", strings.Repeat("а", 500)), // сильнейший (первый)
		hitForContext("b#0", strings.Repeat("б", 500)),
		hitForContext("c#0", strings.Repeat("в", 500)), // слабейший (последний)
	}
	// 500 символов на 3 чанка = доля 166 < minChunkRunes: c выбрасывается,
	// остаток делится на два по 250 — осмысленные фрагменты.
	_, stats := AugmentedQuestionStats("q", hits, 500)
	if stats.Dropped != 1 {
		t.Fatalf("хотели один выброс: %+v", stats)
	}
	if stats.Chunks != 2 || stats.Chunks+stats.Dropped != stats.Requested {
		t.Fatalf("баланс чанков нарушен: chunks=%d dropped=%d requested=%d", stats.Chunks, stats.Dropped, stats.Requested)
	}
	if stats.Fit {
		t.Fatal("Fit должен быть false при выбросах")
	}
	if stats.ContextTokens == 0 || stats.ContextTokens > ContextTokens(500*2)+30 {
		t.Fatalf("токены контекста не в бюджете: %+v", stats)
	}
}
