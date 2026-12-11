package indexer

import (
	"fmt"
	"strings"
)

// fixedChunker cuts the text into sliding windows of Options.Size runes with
// Options.Overlap runes shared between neighbours. Границы окон подгоняются к
// предложениям/словам, чтобы не рвать слова и мысли посередине.
type fixedChunker struct {
	opts Options
}

func (c fixedChunker) Name() string { return "fixed" }

func (c fixedChunker) Chunk(src Source) []Chunk {
	runes := []rune(src.Content)
	size, overlap := c.opts.Size, c.opts.Overlap
	step := size - overlap
	if step <= 0 {
		step = size
	}

	var out []Chunk
	ord := 0
	for start := 0; start < len(runes); {
		end := start + size
		if end > len(runes) {
			end = len(runes)
		}
		if text := trimWindow(runes[start:end], start > 0); text != "" {
			out = append(out, Chunk{
				ID:   chunkID(src.Path, ord),
				Text: text,
				Meta: Metadata{
					Source:   src.Path,
					Title:    src.Title,
					Section:  fmt.Sprintf("часть %d", ord+1),
					Ord:      ord,
					Strategy: c.Name(),
				},
			})
			ord++
		}
		if end == len(runes) {
			break
		}
		start += step
	}
	return out
}

// splitLong cuts one oversized text (например, огромную секцию или абзац) на
// куски не длиннее max символов по границам предложений/слов. Используется
// структурной стратегией для добивки длинных секций.
func splitLong(text string, max int) []string {
	runes := []rune(text)
	if len(runes) <= max {
		return []string{text}
	}
	var out []string
	for start := 0; start < len(runes); {
		end := start + max
		if end > len(runes) {
			end = len(runes)
		}
		if part := trimWindow(runes[start:end], start > 0); part != "" {
			out = append(out, part)
		}
		if end == len(runes) {
			break
		}
		start += max / 2 // перекрытие в половину окна: контекст не теряется
	}
	return out
}

// splitParagraphs groups blank-line-separated paragraphs into blocks no
// longer than max runes. Один гигантский абзац добивается splitLong.
func splitParagraphs(text string, max int) []string {
	var blocks []string
	var cur []string
	curLen := 0
	flush := func() {
		if len(cur) == 0 {
			return
		}
		blocks = append(blocks, strings.Join(cur, "\n\n"))
		cur, curLen = nil, 0
	}
	for _, para := range strings.Split(text, "\n\n") {
		para = strings.TrimSpace(para)
		if para == "" {
			continue
		}
		n := len([]rune(para))
		if n > max {
			flush()
			blocks = append(blocks, splitLong(para, max)...)
			continue
		}
		if curLen+n+2 > max {
			flush()
		}
		cur = append(cur, para)
		curLen += n + 2
	}
	flush()
	return blocks
}
