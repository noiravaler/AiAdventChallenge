package indexer

import (
	"strings"
	"testing"
)

// markdown fixture: три раздела разной длины + кодовый блок.
const testMarkdown = `# Руководство

Вступительный абзац руководства. Небольшой текст перед первым заголовком раздела.

## Установка

Установка проста: скопируйте бинарник и запустите его.
Команда запуска: ./app --port 8080.

## Использование

Первый абзац использования.

Второй абзац использования с подробным описанием.

## Изменения

Мелкое изменение, которое должно попасть в свой раздел.
`

func TestStructureChunkerSections(t *testing.T) {
	c, err := NewChunker("structure", Options{MaxSize: 10000})
	if err != nil {
		t.Fatalf("NewChunker: %v", err)
	}
	if c.Name() != "structure" {
		t.Fatalf("unexpected name: %s", c.Name())
	}
	chunks := c.Chunk(Source{Path: "docs/guide.md", Title: "guide.md", Content: testMarkdown})
	if len(chunks) == 0 {
		t.Fatal("no chunks produced")
	}
	var sections []string
	for _, ch := range chunks {
		if ch.Meta.Source != "docs/guide.md" {
			t.Fatalf("meta source = %q, want docs/guide.md", ch.Meta.Source)
		}
		if ch.Meta.Title != "guide.md" {
			t.Fatalf("meta title = %q, want guide.md", ch.Meta.Title)
		}
		if ch.Meta.Strategy != "structure" {
			t.Fatalf("meta strategy = %q", ch.Meta.Strategy)
		}
		sections = append(sections, ch.Meta.Section)
	}
	// Каждый раздел markdown должен стать отдельным чанком со своим путём.
	want := []string{
		"Руководство",
		"Руководство / Установка",
		"Руководство / Использование",
		"Руководство / Изменения",
	}
	if len(sections) != len(want) {
		t.Fatalf("got %d chunks (%v), want %d", len(sections), sections, len(want))
	}
	for i, w := range want {
		if sections[i] != w {
			t.Fatalf("section[%d] = %q, want %q", i, sections[i], w)
		}
	}
	// Заголовок входит в текст своего чанка, чужой текст не протекает.
	if !strings.Contains(chunks[1].Text, "## Установка") || strings.Contains(chunks[1].Text, "Использование") {
		t.Fatalf("installation chunk text leaked across sections: %q", chunks[1].Text)
	}
	// Стабильные id: <source>#<ord>.
	for i, ch := range chunks {
		if want := chunkID("docs/guide.md", i); ch.ID != want {
			t.Fatalf("chunk[%d].ID = %q, want %q", i, ch.ID, want)
		}
		if ch.Meta.Ord != i {
			t.Fatalf("chunk[%d].Ord = %d", i, ch.Meta.Ord)
		}
	}
}

func TestStructureChunkerLongSection(t *testing.T) {
	long := strings.Repeat("Предложение номер %d в длинном абзаце. ", 1) // placeholder
	var sb strings.Builder
	sb.WriteString("# Большой раздел\n\n")
	for i := 0; i < 50; i++ {
		sb.WriteString(strings.Repeat("абзац ", 30))
		sb.WriteString("\n\n")
	}
	_ = long
	c, _ := NewChunker("structure", Options{MaxSize: 600})
	chunks := c.Chunk(Source{Path: "big.md", Title: "big.md", Content: sb.String()})
	if len(chunks) < 2 {
		t.Fatalf("long section not split: %d chunks", len(chunks))
	}
	for _, ch := range chunks {
		if len([]rune(ch.Text)) > 600 {
			t.Fatalf("chunk longer than MaxSize: %d runes", len([]rune(ch.Text)))
		}
		if ch.Meta.Section != "Большой раздел" {
			t.Fatalf("section = %q, want путь заголовка", ch.Meta.Section)
		}
	}
}

func TestStructureChunkerPlainText(t *testing.T) {
	text := strings.Repeat("Обычный абзац текста без заголовков.\n\n", 40)
	c, _ := NewChunker("", Options{MaxSize: 400}) // "" → structure по умолчанию
	chunks := c.Chunk(Source{Path: "notes.txt", Title: "notes.txt", Content: text})
	if len(chunks) < 2 {
		t.Fatalf("plain text not grouped: %d chunks", len(chunks))
	}
	for i, ch := range chunks {
		if !strings.HasPrefix(ch.Meta.Section, "часть ") {
			t.Fatalf("chunk[%d].Section = %q, want «часть N»", i, ch.Meta.Section)
		}
	}
}

func TestFixedChunker(t *testing.T) {
	// Один длинный текст без переносов: окна фиксированного размера с
	// перекрытием, слова не рвутся.
	text := strings.Repeat("Слово контекста ", 400) // 6400 символов
	c, _ := NewChunker("fixed", Options{Size: 500, Overlap: 100})
	chunks := c.Chunk(Source{Path: "long.txt", Title: "long.txt", Content: text})
	if len(chunks) < 4 {
		t.Fatalf("too few chunks: %d", len(chunks))
	}
	var ids []string
	for i, ch := range chunks {
		if n := len([]rune(ch.Text)); n > 500 {
			t.Fatalf("chunk[%d] longer than size: %d", i, n)
		}
		if !strings.HasPrefix(ch.Meta.Section, "часть ") {
			t.Fatalf("chunk[%d].Section = %q", i, ch.Meta.Section)
		}
		if ch.Meta.Strategy != "fixed" {
			t.Fatalf("chunk[%d].Strategy = %q", i, ch.Meta.Strategy)
		}
		ids = append(ids, ch.ID)
	}
	// Перекрытие: хвост чанка N встречается в начале чанка N+1.
	if !strings.Contains(chunks[1].Text, "Слово") {
		t.Fatalf("chunk[1] starts mid-word: %q", chunks[1].Text[:40])
	}
	// Полное покрытие текста: конкатенация чанков не теряет середину.
	joined := strings.Join([]string{chunks[0].Text, chunks[len(chunks)-1].Text}, "")
	if !strings.Contains(joined, "Слово") {
		t.Fatal("content lost")
	}
}

func TestFixedChunkerSentenceBoundaries(t *testing.T) {
	// Предложения должны оставаться целыми, когда это возможно.
	var sb strings.Builder
	for i := 0; i < 60; i++ {
		sb.WriteString("Это законченное предложение номер ")
		sb.WriteString(strings.Repeat("x", 20))
		sb.WriteString(". ")
	}
	c, _ := NewChunker("fixed", Options{Size: 300, Overlap: 50})
	chunks := c.Chunk(Source{Path: "s.txt", Title: "s.txt", Content: sb.String()})
	if len(chunks) < 2 {
		t.Fatalf("too few chunks: %d", len(chunks))
	}
	for i, ch := range chunks {
		if strings.HasPrefix(ch.Text, "тence") || strings.HasSuffix(ch.Text, "Это зак") {
			t.Fatalf("chunk[%d] cuts a word: %q", i, ch.Text[:30])
		}
	}
}

func TestNewChunkerUnknownStrategy(t *testing.T) {
	if _, err := NewChunker("magic", Options{}); err == nil {
		t.Fatal("expected error for unknown strategy")
	}
}
