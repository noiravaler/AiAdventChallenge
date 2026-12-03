package indexer

import (
	"regexp"
	"strings"
)

// Анализ нарезки (chunking analysis): считаем по готовым чанкам структурные
// дефекты, не требуя эмбеддингов. Эвристики честно приблизительные — их
// назначение сравнивать стратегии между собой, а не выносить приговор:
//
//	broken_sentences — чанк обрывается на полуслове/посреди абзаца (только
//	                   для «прозы», код считается отдельно);
//	broken_tables    — markdown-таблица начинается или заканчивается посреди
//	                   чанка (строка `|...` без шапки/хвоста);
//	broken_lists     — пункт списка оторван от продолжения (маркер в конце
//	                   чанка или продолжение списка в начале);
//	broken_functions — код обрезан внутри тела (незакрытые скобки/фенс);
//	no_header        — чанк продолжает текст без заголовочного контекста
//	                   (начало не является заголовком и предыдущий чанк
//	                   оборвался на середине мысли);
//	no_signature     — кусок кода без сигнатуры функции/класса.

// ChunkAnalysis — сводка дефектов нарезки одной стратегии.
type ChunkAnalysis struct {
	Strategy        string              `json:"strategy"`
	Chunks          int                 `json:"chunks"`
	AvgSize         int                 `json:"avg_size"`
	MinSize         int                 `json:"min_size"`
	MaxSize         int                 `json:"max_size"`
	BrokenSentences int                 `json:"broken_sentences"`
	BrokenTables    int                 `json:"broken_tables"`
	BrokenLists     int                 `json:"broken_lists"`
	BrokenFunctions int                 `json:"broken_functions"`
	NoHeader        int                 `json:"no_header_context"`
	NoSignature     int                 `json:"no_code_signature"`
	Examples        map[string][]string `json:"examples,omitempty"` // до 3 id на категорию
}

var (
	listMarkerRe  = regexp.MustCompile(`^\s*([-*+•]|\d+[.)])\s`)
	headingRe     = regexp.MustCompile(`^#{1,6}\s`)
	tableSepRe    = regexp.MustCompile(`^\s*\|?[\s:|-]*-{2,}[\s:|-]*\|?\s*$`)
	sigRe         = regexp.MustCompile(`^\s*(func\s|def\s|class\s|function\s|fn\s|public\s|private\s|protected\s|async\s|const\s+\w+\s*=\s*(async\s*)?\()`)
	codeWordRe    = regexp.MustCompile(`^\s*(func|def|class|function|fn|public|private|protected|async|const|var|let|return|if|for|while|import|package|type|struct|interface)\b`)
	sentenceEndRe = regexp.MustCompile("[.!?:…»\"'’\\)\\]]$|```$|\\}$|\\)$|;$")
)

// AnalyzeChunks считает метрики нарезки для упорядоченного списка чанков
// (порядок внутри источника важен: он определяет «продолжение» текста).
func AnalyzeChunks(chunks []Chunk) ChunkAnalysis {
	ca := ChunkAnalysis{Strategy: strategyOf(chunks)}
	ca.Examples = map[string][]string{}
	if len(chunks) == 0 {
		return ca
	}

	ca.MinSize = 1 << 30
	var total int
	addExample := func(cat, id string) {
		if len(ca.Examples[cat]) < 3 {
			ca.Examples[cat] = append(ca.Examples[cat], id)
		}
	}

	bySource := map[string][]Chunk{}
	var order []string
	for _, c := range chunks {
		if _, ok := bySource[c.Meta.Source]; !ok {
			order = append(order, c.Meta.Source)
		}
		bySource[c.Meta.Source] = append(bySource[c.Meta.Source], c)
		size := len([]rune(c.Text))
		ca.Chunks++
		total += size
		if size < ca.MinSize {
			ca.MinSize = size
		}
		if size > ca.MaxSize {
			ca.MaxSize = size
		}
	}
	ca.AvgSize = total / ca.Chunks

	for _, src := range order {
		srcChunks := bySource[src]
		prev := Chunk{Meta: Metadata{Ord: -1}}
		for _, c := range srcChunks {
			lines := nonEmptyLines(c.Text)
			if len(lines) == 0 {
				continue
			}
			first, last := lines[0], lines[len(lines)-1]
			codeLines := 0
			for _, ln := range lines {
				if isCodeLine(ln) {
					codeLines++
				}
			}
			codeHeavy := codeLines >= 3 || strings.Count(c.Text, "```") > 0

			// Разорванное предложение (только для не-кодовых чанков).
			if !codeHeavy && !sentenceEndRe.MatchString(strings.TrimSpace(last)) {
				ca.BrokenSentences++
				addExample("broken_sentences", c.ID)
			}
			// Таблица посреди чанка.
			if strings.HasPrefix(strings.TrimSpace(first), "|") && !hasTableSepBefore(lines, first) {
				ca.BrokenTables++
				addExample("broken_tables", c.ID)
			} else if strings.HasPrefix(strings.TrimSpace(last), "|") && !tableSepRe.MatchString(strings.TrimSpace(last)) {
				ca.BrokenTables++
				addExample("broken_tables", c.ID)
			}
			// Список, разорванный границей чанка.
			if listMarkerRe.MatchString(strings.TrimSpace(last)) && len(strings.TrimSpace(last)) < 120 {
				ca.BrokenLists++
				addExample("broken_lists", c.ID)
			} else if prev.Meta.Ord >= 0 &&
				listMarkerRe.MatchString(strings.TrimSpace(first)) &&
				listMarkerRe.MatchString(prevLastLine(prev)) &&
				prevLastLine(prev) != last {
				ca.BrokenLists++
				addExample("broken_lists", c.ID)
			}
			// Код, обрезанный внутри тела: дисбаланс скобок или незакрытый фенс.
			if strings.Count(c.Text, "```")%2 == 1 ||
				strings.Count(c.Text, "{") > strings.Count(c.Text, "}") {
				ca.BrokenFunctions++
				addExample("broken_functions", c.ID)
			}
			// Чанк без заголовочного контекста: не начинается с заголовка,
			// продолжая мысль предыдущего чанка.
			if prev.Meta.Ord >= 0 &&
				!headingRe.MatchString(strings.TrimSpace(first)) &&
				!strings.HasPrefix(strings.TrimSpace(first), "## ") &&
				!strings.HasPrefix(strings.TrimSpace(c.Text), "```") &&
				!sentenceEndRe.MatchString(strings.TrimSpace(prevLastLine(prev))) {
				ca.NoHeader++
				addExample("no_header", c.ID)
			}
			// Код без сигнатуры: кода много, объявления нет.
			if codeHeavy && !sigRe.MatchString(c.Text) && prev.Meta.Ord >= 0 {
				ca.NoSignature++
				addExample("no_signature", c.ID)
			}

			prev = c
		}
	}
	return ca
}

func strategyOf(chunks []Chunk) string {
	if len(chunks) == 0 {
		return ""
	}
	return chunks[0].Meta.Strategy
}

func nonEmptyLines(text string) []string {
	raw := strings.Split(text, "\n")
	out := make([]string, 0, len(raw))
	for _, ln := range raw {
		if t := strings.TrimSpace(ln); t != "" {
			out = append(out, strings.TrimRight(ln, " \t"))
		}
	}
	return out
}

func prevLastLine(c Chunk) string {
	lines := nonEmptyLines(c.Text)
	if len(lines) == 0 {
		return ""
	}
	return strings.TrimSpace(lines[len(lines)-1])
}

func isCodeLine(ln string) bool {
	t := strings.TrimSpace(ln)
	if t == "" {
		return false
	}
	if strings.HasPrefix(t, "```") {
		return true
	}
	if codeWordRe.MatchString(t) {
		return true
	}
	// строка с отступом — вероятный код
	if strings.HasPrefix(ln, "    ") || strings.HasPrefix(ln, "\t") {
		return true
	}
	return false
}

func hasTableSepBefore(lines []string, first string) bool {
	for _, ln := range lines {
		if strings.TrimSpace(ln) == strings.TrimSpace(first) {
			return false
		}
		if tableSepRe.MatchString(strings.TrimSpace(ln)) {
			return true
		}
	}
	return false
}
