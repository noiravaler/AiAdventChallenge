package indexer

import (
	"strings"
	"testing"
)

func hitFor(id, source, section, text string) Hit {
	return Hit{
		Record: Record{
			Chunk: Chunk{ID: id, Text: text, Meta: Metadata{Source: source, Section: section}},
		},
		Score: 0.9,
	}
}

// Пустой результат поиска — вопрос уходит модели без изменений.
func TestAugmentedQuestionNoHits(t *testing.T) {
	q := "как собрать проект?"
	if got := AugmentedQuestion(q, nil, 4000); got != q {
		t.Fatalf("want unchanged question, got %q", got)
	}
}

// Обычный случай: инструкция, нумерованные чанки с источниками и разделами,
// вопрос в конце.
func TestAugmentedQuestionFormat(t *testing.T) {
	hits := []Hit{
		hitFor("docs/a.md#0", "docs/a.md", "Введение", "текст про установку"),
		hitFor("docs/b.md#3", "docs/b.md", "—", "текст про сборку"),
	}
	got := AugmentedQuestion("как собрать?", hits, 4000)
	for _, want := range []string{
		AugmentInstruction,
		"Контекст:",
		"[1] docs/a.md · Введение · id docs/a.md#0",
		"[2] docs/b.md · — · id docs/b.md#3",
		"текст про установку",
		"\nВопрос: как собрать?",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("augmented question misses %q:\n%s", want, got)
		}
	}
	if strings.Index(got, "[1]") > strings.Index(got, "Вопрос:") {
		t.Fatalf("context must precede the question:\n%s", got)
	}
	// Инструкция требует структурированный ответ: ответ → источники
	// (source · section · chunk_id) → цитаты; и правило «не знаю».
	for _, want := range []string{"«Ответ»", "«Источники»", "«Цитаты»", "Не знаю"} {
		if !strings.Contains(AugmentInstruction, want) {
			t.Fatalf("instruction misses %q:\n%s", want, AugmentInstruction)
		}
	}
}

// Нет релевантных чанков (ниже порога) — вместо контекста уходит
// принудительная инструкция «не знаю» с просьбой уточнить вопрос.
func TestNoAnswerPrompt(t *testing.T) {
	got := NoAnswerPrompt("  как собрать проект?  ")
	for _, want := range []string{
		"Не знаю",
		"не найдено релевантных фрагментов",
		"попроси пользователя уточнить",
		"Вопрос: как собрать проект?",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("no-answer prompt misses %q:\n%s", want, got)
		}
	}
	if strings.Contains(got, "Контекст:") {
		t.Fatalf("no-answer prompt must not carry context:\n%s", got)
	}
}

// Бюджет maxChars делится поровну между чанками: длинные тексты обрезаются.
func TestAugmentedQuestionMaxChars(t *testing.T) {
	long := strings.Repeat("а", 500)
	hits := []Hit{hitFor("a#0", "a.md", "s", long), hitFor("b#0", "b.md", "s", long)}
	got := AugmentedQuestion("q", hits, 600) // по 300 символов на чанк (≥ minChunkRunes)
	if n := strings.Count(got, "…"); n != 2 {
		t.Fatalf("want 2 clipped chunks, got %d:\n%s", n, got)
	}
	// Каждый текст укорочен до своей доли (1000 рун + многоточие).
	if strings.Count(got, long) != 0 {
		t.Fatal("long text was not clipped")
	}
}

// Маленький бюджет: чанкам достаётся меньше minChunkRunes — слабейший
// (последний) выбрасывается целиком, огрызки без контекста не полезны.
// Один чанк не выбрасывается: неполный контекст лучше пустого.
func TestAugmentedQuestionTinyBudget(t *testing.T) {
	hits := []Hit{
		hitFor("a#0", "a.md", "s", "alpha"),
		hitFor("b#0", "b.md", "s", "beta"),
		hitFor("c#0", "c.md", "s", "gamma"),
	}
	got, stats := AugmentedQuestionStats("q", hits, 3)
	if stats.Dropped != 2 || stats.Chunks != 1 {
		t.Fatalf("want 2 dropped, 1 kept; got dropped=%d chunks=%d (%+v)", stats.Dropped, stats.Chunks, stats)
	}
	for _, want := range []string{"[1] a.md", "Вопрос: q"} {
		if !strings.Contains(got, want) {
			t.Fatalf("tiny budget lost part of the prompt, misses %q:\n%s", want, got)
		}
	}
	for _, gone := range []string{"[2] b.md", "[3] c.md"} {
		if strings.Contains(got, gone) {
			t.Fatalf("weak chunk should be dropped, but present: %s\n%s", gone, got)
		}
	}
	if strings.Count(got, "gamma") != 0 {
		t.Fatalf("dropped chunk text must be absent:\n%s", got)
	}
}
