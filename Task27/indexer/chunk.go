// Package indexer implements the document indexing pipeline:
// chunking → embeddings → index storage (SQLite / JSON) → search.
//
// Пайплайн офлайн: индекс строится по явной команде (CLI-флаг -index-src,
// POST /api/index) и дальше только читается поиском (CLI -index-search,
// POST /api/search, инструмент модели search_index). Хранилище выбирается
// через AI_INDEX_STORE: SQLite (основной, транзакционный) или JSON
// (человекочитаемый экспорт). Поиск — точный brute-force cosine по
// нормализованным векторам: без cgo-зависимостей, для локальных объёмов
// быстрее сетевого вызова к модели эмбеддингов.
package indexer

import (
	"fmt"
	"strings"
)

// Metadata is the per-chunk metadata stored next to the text and vector.
type Metadata struct {
	Source   string `json:"source"`             // путь к файлу-источнику (как передан при индексации)
	Title    string `json:"title"`              // имя файла
	Section  string `json:"section"`            // заголовок раздела (structure) / «часть N» (fixed)
	Ord      int    `json:"ord"`                // порядковый номер чанка внутри источника (с нуля)
	Strategy string `json:"strategy"`           // стратегия нарезки: fixed | structure
}

// Chunk is a text fragment with its metadata. The embedding vector is
// attached later, turning the chunk into a Record.
type Chunk struct {
	ID   string   `json:"chunk_id"` // стабильный идентификатор: "<source>#<ord>"
	Text string   `json:"text"`
	Meta Metadata `json:"meta"`
}

// Record is a chunk together with its normalized embedding vector.
type Record struct {
	Chunk
	Vector []float32 `json:"vector"`
}

// Source is one loaded document: path, display title and text content.
type Source struct {
	Path    string // путь к файлу (совпадает с Metadata.Source чанков)
	Title   string // имя файла
	Content string // полный текст файла
}

// Chunker splits one loaded source into chunks according to a strategy.
type Chunker interface {
	// Name returns the strategy name stored in chunk metadata ("fixed" or
	// "structure").
	Name() string
	// Chunk cuts the source into ordered chunks with stable ids.
	Chunk(src Source) []Chunk
}

// Options groups chunking parameters shared by the strategies.
type Options struct {
	Strategy string // "fixed" | "structure" ("" → structure)
	Size     int    // fixed: размер окна в символах (рунах)
	Overlap  int    // fixed: перекрытие соседних окон в символах
	MaxSize  int    // structure: максимум символов на секцию/чанк
}

// Defaults for Options (see withDefaults).
const (
	DefaultStrategy   = "structure"
	DefaultSize       = 800
	DefaultOverlap    = 100
	DefaultStructSize = 1200
)

// withDefaults fills zero values and sanity-clamps the parameters.
func (o Options) withDefaults() Options {
	if o.Strategy == "" {
		o.Strategy = DefaultStrategy
	}
	if o.Size <= 0 {
		o.Size = DefaultSize
	}
	if o.Overlap < 0 {
		o.Overlap = 0
	}
	if o.Overlap >= o.Size {
		o.Overlap = o.Size / 2 // окно обязано продвигаться вперёд
	}
	if o.MaxSize <= 0 {
		o.MaxSize = DefaultStructSize
	}
	return o
}

// NewChunker builds a chunker for the named strategy ("fixed" or
// "structure"; "" means the default structure strategy).
func NewChunker(strategy string, opts Options) (Chunker, error) {
	opts = opts.withDefaults()
	switch strings.ToLower(strings.TrimSpace(strategy)) {
	case "", DefaultStrategy:
		return structureChunker{opts: opts}, nil
	case "fixed":
		return fixedChunker{opts: opts}, nil
	default:
		return nil, fmt.Errorf("неизвестная стратегия chunking: %q (доступны fixed, structure)", strategy)
	}
}

// chunkID builds the stable chunk id: "<source>#<ord>". Повторная индексация
// того же источника перезаписывает его чанки с теми же id — дедупликация
// бесплатна.
func chunkID(source string, ord int) string {
	return fmt.Sprintf("%s#%d", source, ord)
}

// isSentenceEnd reports whether r ends a sentence (или абзац) — границы
// предпочтительны при нарезке, чтобы не рвать мысли посередине.
func isSentenceEnd(r rune) bool {
	switch r {
	case '.', '!', '?', '…', '\n':
		return true
	}
	return false
}

// isBoundaryRune reports whether r is a word/sentence boundary suitable for
// shifting a window start forward.
func isBoundaryRune(r rune) bool {
	switch r {
	case ' ', '\n', '\t', '.', '!', '?', '…':
		return true
	}
	return false
}

// trimWindow trims a raw rune window to nice boundaries: не начинаем с
// середины слова (skipHead) и стараемся закончить на границе предложения,
// при её отсутствии — на границе слова. Поиск границ идёт в последней трети
// окна, чтобы не съесть слишком много текста.
func trimWindow(w []rune, skipHead bool) string {
	lo, hi := 0, len(w)
	if skipHead {
		cut := -1
		limit := len(w)
		if limit > 64 {
			limit = 64
		}
		for i := 0; i < limit; i++ {
			if isBoundaryRune(w[i]) {
				cut = i + 1
				break
			}
		}
		if cut > 0 {
			lo = cut
		}
	}
	if hi <= lo {
		return ""
	}
	// Граница предложения в последней трети окна.
	searchFrom := hi - (hi-lo)/3 - 1
	if searchFrom < lo {
		searchFrom = lo
	}
	cut := -1
	for i := hi - 1; i >= searchFrom; i-- {
		if isSentenceEnd(w[i]) {
			cut = i + 1
			break
		}
	}
	if cut > 0 {
		hi = cut
	} else {
		// Граница слова: отступаем к последнему пробелу/переводу строки.
		for i := hi - 1; i >= searchFrom; i-- {
			if w[i] == ' ' || w[i] == '\n' || w[i] == '\t' {
				hi = i
				break
			}
		}
	}
	return strings.TrimSpace(string(w[lo:hi]))
}
