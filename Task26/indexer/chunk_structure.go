package indexer

import (
	"fmt"
	"strings"
)

// structureChunker respects the document structure: markdown заголовки
// (#/##/###…) открывают новые секции (путь заголовков попадает в
// Metadata.Section), слишком длинные секции добиваются нарезкой по абзацам.
// Текст без заголовков (plain text, код, JSON) делится на абзацы,
// сгруппированные до MaxSize символов.
type structureChunker struct {
	opts Options
}

func (c structureChunker) Name() string { return "structure" }

func (c structureChunker) Chunk(src Source) []Chunk {
	lines := strings.Split(src.Content, "\n")

	type section struct {
		title string   // путь заголовков: "Установка / Быстрый старт"
		lines []string // строки секции (первая — сам заголовок)
	}

	var sections []section
	var stack []string // путь заголовков, начиная с h1
	var cur []string

	flush := func() {
		text := strings.TrimSpace(strings.Join(cur, "\n"))
		cur = nil
		if text == "" {
			return
		}
		sections = append(sections, section{title: strings.Join(stack, " / "), lines: strings.Split(text, "\n")})
	}

	for _, line := range lines {
		if level, title, ok := parseHeading(line); ok {
			flush()
			for len(stack) < level-1 {
				stack = append(stack, "") // пропуск уровня (## без #) — не падаем
			}
			stack = stack[:level-1]
			stack = append(stack, title)
			cur = append(cur, line) // заголовок остаётся в тексте секции
			continue
		}
		cur = append(cur, line)
	}
	flush()

	var out []Chunk
	ord := 0
	addChunk := func(text, title string) {
		section := title
		if section == "" {
			section = fmt.Sprintf("часть %d", ord+1) // текст без заголовков — нумеруем части
		}
		out = append(out, Chunk{
			ID:   chunkID(src.Path, ord),
			Text: text,
			Meta: Metadata{
				Source:   src.Path,
				Title:    src.Title,
				Section:  section,
				Ord:      ord,
				Strategy: c.Name(),
			},
		})
		ord++
	}

	for _, sec := range sections {
		if len([]rune(strings.Join(sec.lines, "\n"))) <= c.opts.MaxSize {
			addChunk(strings.Join(sec.lines, "\n"), sec.title)
			continue
		}
		// Длинная секция: режем по абзацам, сохраняя путь заголовков.
		for _, block := range splitParagraphs(strings.Join(sec.lines, "\n"), c.opts.MaxSize) {
			addChunk(block, sec.title)
		}
	}
	return out
}

// parseHeading распознаёт ATX-заголовки markdown: от "#" до "######",
// необязательно с закрывающими "#". Возвращает уровень (1..6) и текст.
func parseHeading(line string) (level int, title string, ok bool) {
	if !strings.HasPrefix(line, "#") {
		return 0, "", false
	}
	n := 0
	for n < len(line) && line[n] == '#' {
		n++
	}
	if n > 6 || n >= len(line) || (line[n] != ' ' && line[n] != '\t') {
		return 0, "", false
	}
	title = strings.TrimSpace(strings.TrimRight(line[n:], "# \t"))
	if title == "" {
		return 0, "", false
	}
	return n, title, true
}
