package indexer

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"time"
)

// Pipeline ties the four stages together: загрузка источников → chunking →
// эмбеддинги → сохранение. Один Pipeline на операцию: Build строит индекс,
// Query ищет по нему.
type Pipeline struct {
	Embedder *Embedder
	Store    IndexStore
	Opts     Options
	Logf     func(format string, args ...any) // прогресс в консоль (опционально)
}

// NewPipeline creates a pipeline; opts zero values mean the defaults.
func NewPipeline(embedder *Embedder, store IndexStore, opts Options) *Pipeline {
	return &Pipeline{Embedder: embedder, Store: store, Opts: opts.withDefaults()}
}

func (p *Pipeline) logf(format string, args ...any) {
	if p.Logf != nil {
		p.Logf(format, args...)
	}
}

// BuildResult is the summary of one Build run.
type BuildResult struct {
	Sources   int          `json:"sources"`
	Chunks    int          `json:"chunks"`
	Dim       int          `json:"dim"`
	Strategy  string       `json:"strategy"`
	Model     string       `json:"model"`
	Store     string       `json:"store"`
	Duration  string       `json:"duration"`
	PerSource []SourceInfo `json:"per_source,omitempty"`
}

// Build indexes the given paths (files or directories). Каждый источник
// сохраняется атомарно: повторная индексация того же пути обновляет его
// чанки, не задевая остальные источники.
func (p *Pipeline) Build(ctx context.Context, paths ...string) (BuildResult, error) {
	started := time.Now()
	res := BuildResult{Strategy: p.Opts.Strategy, Model: p.Embedder.Model(), Store: p.Store.Name()}

	chunker, err := NewChunker(p.Opts.Strategy, p.Opts)
	if err != nil {
		return res, err
	}

	// 1. Загрузка и нарезка.
	var chunks []Chunk
	for _, path := range paths {
		srcs, err := LoadSource(path)
		if err != nil {
			return res, fmt.Errorf("%s: %w", path, err)
		}
		for _, src := range srcs {
			cs := chunker.Chunk(src)
			chunks = append(chunks, cs...)
			res.PerSource = append(res.PerSource, SourceInfo{Source: src.Path, Title: src.Title, Chunks: len(cs)})
			p.logf("indexer: %s → %d чанков", src.Path, len(cs))
		}
	}
	if len(chunks) == 0 {
		return res, fmt.Errorf("не найдено текстовых файлов для индексации")
	}
	res.Sources = len(res.PerSource)
	res.Chunks = len(chunks)

	// 2. Эмбеддинги (батчами, с прогрессом).
	texts := make([]string, len(chunks))
	for i, c := range chunks {
		texts[i] = c.Text
	}
	vectors, err := p.Embedder.Embed(ctx, texts)
	if err != nil {
		return res, fmt.Errorf("эмбеддинги: %w", err)
	}
	res.Dim = len(vectors[0])
	p.logf("indexer: %d эмбеддингов по %d измерений (%s)", len(vectors), res.Dim, p.Embedder.Model())

	// 3. Сохранение: группируем по источникам (порядок стабильный).
	bySource := map[string][]Record{}
	var order []string
	for i, c := range chunks {
		if _, ok := bySource[c.Meta.Source]; !ok {
			order = append(order, c.Meta.Source)
		}
		bySource[c.Meta.Source] = append(bySource[c.Meta.Source], Record{Chunk: c, Vector: vectors[i]})
	}
	sort.Strings(order)

	now := nowStamp()
	saved := 0
	for _, src := range order {
		recs := bySource[src]
		info := SourceInfo{
			Source:    src,
			Title:     recs[0].Meta.Title,
			Chunks:    len(recs),
			Strategy:  p.Opts.Strategy,
			Model:     p.Embedder.Model(),
			Dim:       res.Dim,
			UpdatedAt: now,
		}
		if err := p.Store.SaveSource(info, recs); err != nil {
			return res, fmt.Errorf("сохранение %s: %w", src, err)
		}
		saved++
		p.logf("indexer: сохранено %s (%d чанков)", src, len(recs))
	}
	_ = saved

	res.Duration = time.Since(started).Round(time.Millisecond).String()
	// Время индексации остаётся в самом индексе — статус и блок «Индекс»
	// показывают его для каждой стратегии без пересборки.
	if err := p.Store.SetMeta("duration", res.Duration); err != nil {
		p.logf("indexer: не сохранил время индексации: %v", err)
	}
	return res, nil
}

// Query embeds the question and returns the top-k most similar chunks.
// k <= 0 означает 5. filter (опционально) ограничивает поиск по метаданным.
func (p *Pipeline) Query(ctx context.Context, query string, k int, filter func(Metadata) bool) ([]Hit, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return nil, fmt.Errorf("пустой поисковый запрос")
	}
	vec, err := p.Embedder.EmbedOne(ctx, query)
	if err != nil {
		return nil, fmt.Errorf("эмбеддинг запроса: %w", err)
	}
	records, err := p.Store.All()
	if err != nil {
		return nil, fmt.Errorf("чтение индекса: %w", err)
	}
	return Search(records, vec, k, filter), nil
}

// QueryHybrid — векторный и лексический поиск рядом, объединённые через RRF.
// Векторная ветка: эмбеддинг запроса + cosine по индексу (k кандидатов).
// Лексическая ветка: FTS5/BM25 по точным словам (реализует только SQLite-
// хранилище; для JSON-хранилища гибрид деградирует к векторному поиску).
// Итоговый список — top-k по RRF; Cosine/BM25/ранги ступеней сохранены
// в каждом Hit для панели «Детали».
func (p *Pipeline) QueryHybrid(ctx context.Context, query string, k int, filter func(Metadata) bool) ([]Hit, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return nil, fmt.Errorf("пустой поисковый запрос")
	}
	if k <= 0 {
		k = 5
	}
	vec, err := p.Embedder.EmbedOne(ctx, query)
	if err != nil {
		return nil, fmt.Errorf("эмбеддинг запроса: %w", err)
	}
	records, err := p.Store.All()
	if err != nil {
		return nil, fmt.Errorf("чтение индекса: %w", err)
	}
	vecHits := Search(records, vec, k, filter)

	// Лексическая ступень отдаёт в слияние втрое больше кандидатов, чем
	// векторная: чанки с редкой лексикой (код, имена функций) часто имеют
	// слабый cosine и одно-два совпадения по BM25 — при одинаковом k они
	// не доехали до RRF (пример: чанк ShouldRetry был 19-м лексически и
	// 7-м векторно, но в топ-15 ни одной ступени целиком не попадал и
	// выпадал из финала). RRF и топ-K после слияния удерживают точность.
	var lexHits []Hit
	if lex := AsLexStore(p.Store); lex != nil {
		lexHits, err = lex.LexSearch(query, 3*k, filter)
		if err != nil {
			return nil, fmt.Errorf("лексический поиск: %w", err)
		}
	}
	return MergeHybrid(vecHits, lexHits, k), nil
}

// FormatHits renders hits as text — единый формат для CLI, HTTP-ответа и
// инструмента search_index, который читает модель. Длинные тексты чанков
// обрезаются до maxChars символов.
func FormatHits(hits []Hit, maxChars int) string {
	if len(hits) == 0 {
		return "по запросу ничего не найдено"
	}
	if maxChars <= 0 {
		maxChars = 600
	}
	var sb strings.Builder
	for i, h := range hits {
		section := h.Meta.Section
		if section == "" {
			section = "—"
		}
		fmt.Fprintf(&sb, "[%d] score %.3f · %s · %s · id %s\n%s\n",
			i+1, h.Score, h.Meta.Source, section, h.ID, clipText(h.Text, maxChars))
		if i < len(hits)-1 {
			sb.WriteString("\n")
		}
	}
	return strings.TrimRight(sb.String(), "\n")
}
