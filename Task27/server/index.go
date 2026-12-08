// HTTP API пайплайна индексации (пакет indexer): пересборка индекса из папки
// docs (AI_INDEX_DOCS — единственный источник, путь из запроса не
// принимается), статус индекса и поиск top-k по запросу. Обработчики
// stateless: хранилище открывается на каждый запрос — индекс можно
// перестроить и тут же искать по свежей версии.
package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"

	"ai-chat-go/indexer"
)

// indexPipeline собирает Pipeline из конфига приложения с переопределением
// параметров, пришедших в запросе.
func (s *Server) indexPipeline(override indexer.Options, storeKind string) (*indexer.Pipeline, func(), error) {
	opts := indexer.Options{
		Strategy: s.cfg.IndexStrategy,
		Size:     s.cfg.IndexChunkSize,
		Overlap:  s.cfg.IndexChunkOverlap,
	}
	if override.Strategy != "" {
		opts.Strategy = override.Strategy
	}
	if override.Size > 0 {
		opts.Size = override.Size
	}
	if override.Overlap > 0 {
		opts.Overlap = override.Overlap
	}
	kind := s.cfg.IndexStore
	if storeKind != "" {
		kind = storeKind
	}
	store, err := indexer.OpenStore(kind, s.cfg.IndexDB)
	if err != nil {
		return nil, nil, err
	}
	embedder := s.embedder()
	return indexer.NewPipeline(embedder, store, opts), func() { store.Close() }, nil
}

// handleIndexBuild (POST /api/index) пересобирает индекс из папки docs
// (AI_INDEX_DOCS) — единственного источника индексации, путь из запроса не
// принимается. Необязательное тело уточняет параметры chunking:
// {"strategy": "structure", "chunk_size": 800, "overlap": 100,
// "store": "sqlite"} → статистика построения; если в папке docs нет
// текстовых файлов — ok:false с пояснением, а не ошибка.
func (s *Server) handleIndexBuild(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Strategy  string `json:"strategy"`
		ChunkSize int    `json:"chunk_size"`
		Overlap   int    `json:"overlap"`
		Store     string `json:"store"`
	}
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	p, closeStore, err := s.indexPipeline(indexer.Options{
		Strategy: in.Strategy,
		Size:     in.ChunkSize,
		Overlap:  in.Overlap,
	}, in.Store)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	defer closeStore()

	docs := s.cfg.IndexDocs
	if !indexer.DirHasTextFiles(docs) {
		writeJSON(w, map[string]any{
			"ok":   false,
			"note": fmt.Sprintf("в папке %s нет текстовых файлов — добавьте документы (.md, .txt, …) и повторите", docs),
		})
		return
	}
	res, err := p.Build(r.Context(), docs)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	writeJSON(w, struct {
		indexer.BuildResult
		OK bool `json:"ok"`
	}{res, true})
}

// handleIndexStatus (GET /api/index/status) возвращает сводку индекса:
// число чанков и источников, модель эмбеддингов, реестр источников, плюс
// handleIndexStatus (GET /api/index/status) — сводка текущего индекса:
// чанки, источники, размерность, модель эмбеддингов. Источник статистики —
// активное хранилище (indexPipeline), данные актуальны после пересборки.
func (s *Server) handleIndexStatus(w http.ResponseWriter, _ *http.Request) {
	p, closeStore, err := s.indexPipeline(indexer.Options{}, "")
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	defer closeStore()

	st, err := p.Store.Stats()
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	writeJSON(w, st)
}

// handleIndexSearch (POST /api/search) ищет по индексу:
// {"query": "...", "k": 5, "source": "docs", "lex": true, "rerank": true,
// "rewrite": false} → итоговая выдача со ступенями. Ступени включаются
// тумблерами UI и перекрывают конфиг: "lex" — лексический поиск в гибриде
// (вектор + FTS5/BM25 через RRF; false — чистый векторный), "rerank" —
// второй этап (реранкер: порог + топ-K после), "rewrite" — переформули-
// рование запроса моделью перед поиском. Параметр "hybrid" сохранён как
// синоним "lex": false отключает лексику. Необязательный source
// ограничивает поиск одним источником.
func (s *Server) handleIndexSearch(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Query   string `json:"query"`
		K       int    `json:"k"`
		Source  string `json:"source"`
		Lex     *bool  `json:"lex"`
		Hybrid  *bool  `json:"hybrid"`
		Rerank  *bool  `json:"rerank"`
		Rewrite *bool  `json:"rewrite"`
	}
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	if in.Query == "" {
		http.Error(w, "нужен запрос: {\"query\": \"...\"}", http.StatusBadRequest)
		return
	}
	if in.K <= 0 {
		in.K = s.cfg.IndexTopK
	}
	lex := in.Lex
	if lex == nil { // "hybrid": false — старое имя тумблера лексики
		lex = in.Hybrid
	}
	out, err := s.searchIndex(r.Context(), in.Query, in.K, searchOptions{
		Source:  in.Source,
		Lexical: resolve(lex, true),
		Rerank:  resolve(in.Rerank, s.cfg.Rerank),
		Rewrite: resolve(in.Rewrite, false),
	})
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	writeJSON(w, out)
}

// searchOptions — переключатели ступеней поиска (переопределения из запроса).
type searchOptions struct {
	Source  string // фильтр по источнику
	Lexical bool   // лексический поиск в гибриде (false — чистый векторный)
	Rerank  bool   // второй этап: реранкер-модель
	Rewrite bool   // переформулировка запроса моделью перед поиском
}

// searchResult — ответ поиска: поисковый запрос, финальная выдача, ступени.
type searchResult struct {
	Query     string           `json:"query"`
	Rewritten bool             `json:"rewritten,omitempty"`
	Rewrite   map[string]any   `json:"rewrite,omitempty"`
	Stage1    []map[string]any `json:"stage1,omitempty"`
	Rerank    map[string]any   `json:"rerank,omitempty"`
	Hits      []indexer.Hit    `json:"hits"`
	Text      string           `json:"text"`
}

// searchIndex — единый двухступенчатый поиск для HTTP API: гибридная первая
// ступень (топ-K до), реранкер с порогом и топ-K после; опционально —
// переформулировка запроса и чистый векторный режим для сравнения.
func (s *Server) searchIndex(ctx context.Context, query string, k int, opts searchOptions) (searchResult, error) {
	out := searchResult{Query: query}
	store, err := indexer.OpenStore(s.cfg.IndexStore, s.cfg.IndexDB)
	if err != nil {
		return out, err
	}
	defer store.Close()
	st, err := store.Stats()
	if err == nil && st.Chunks == 0 {
		out.Text = "индекс не построен — нажмите «Пересобрать индекс»"
		out.Hits = []indexer.Hit{}
		return out, nil
	}
	if err == nil && st.Model != "" && st.Model != s.currentEmbedModel() {
		return out, fmt.Errorf("индекс построен моделью %s, а выбрана %s — пересоберите индекс (блок «Модель эмбеддингов»)", st.Model, s.currentEmbedModel())
	}
	embedder := s.embedder()
	p := indexer.NewPipeline(embedder, store, indexer.Options{
		Strategy: s.cfg.IndexStrategy,
		Size:     s.cfg.IndexChunkSize,
		Overlap:  s.cfg.IndexChunkOverlap,
	})

	if opts.Rewrite {
		if q, err := s.rewriteQuery(ctx, query); err == nil && q != "" {
			out.Query, out.Rewritten = q, true
		} else if err != nil {
			out.Rewrite = map[string]any{"error": err.Error()}
		}
	}

	var filter func(indexer.Metadata) bool
	if src := opts.Source; src != "" {
		filter = func(m indexer.Metadata) bool { return m.Source == src }
	}
	before := k
	if opts.Rerank && before < s.cfg.RagTopKBefore {
		before = s.cfg.RagTopKBefore // воронка: топ-K до > топ-K после
	}

	var stage1 []indexer.Hit
	if opts.Lexical {
		stage1, err = p.QueryHybrid(ctx, out.Query, before, filter)
	} else {
		stage1, err = p.Query(ctx, out.Query, before, filter)
	}
	if err != nil {
		return out, err
	}
	out.Stage1 = ragHitList(stage1)

	if opts.Rerank {
		final, info := s.rerankHits(ctx, out.Query, stage1, k, true)
		out.Hits = final
		out.Rerank = map[string]any{
			"enabled":   info.Enabled,
			"model":     info.Model,
			"min_score": info.MinScore,
			"before":    info.Before,
			"after":     info.After,
			"filtered":  info.Filtered,
			"error":     info.Error,
		}
	} else {
		// Без реранкера действует прежний порог cosine (AI_RAG_MIN_SCORE).
		final := stage1
		if min := float32(s.cfg.RagMinScore); min > 0 {
			f := make([]indexer.Hit, 0, len(final))
			for _, h := range final {
				if h.Cosine >= min {
					f = append(f, h)
				}
			}
			final = f
		}
		if len(final) > k {
			final = final[:k]
		}
		out.Hits = final
	}
	out.Text = indexer.FormatHits(out.Hits, 600)
	return out, nil
}

// handleIndexSearchCompare (POST /api/search/compare) сравнивает выдачу
// по исходному вопросу и по переформулированному: оба прогона — один
// пайплайн (гибрид + реранкер), отличается только строка запроса.
// Ответ: {"original": {...}, "rewritten": {...}} — для блока сравнения UI.
func (s *Server) handleIndexSearchCompare(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Query string `json:"query"`
		K     int    `json:"k"`
	}
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	if in.Query == "" {
		http.Error(w, "нужен запрос: {\"query\": \"...\"}", http.StatusBadRequest)
		return
	}
	if in.K <= 0 {
		in.K = s.cfg.IndexTopK
	}
	opts := searchOptions{Lexical: true, Rerank: s.cfg.Rerank}
	original, err := s.searchIndex(r.Context(), in.Query, in.K, opts)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	rewritten, err := s.searchIndex(r.Context(), in.Query, in.K, mergeOptions(opts, searchOptions{Rewrite: true}))
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	writeJSON(w, map[string]any{
		"question":  in.Query,
		"original":  original,
		"rewritten": rewritten,
	})
}

// mergeOptions объединяет базовые опции с переопределениями (непустые поля
// замены победителя). Достаточно для bool-полей: в compare рерайт всегда on.
func mergeOptions(base, over searchOptions) searchOptions {
	out := base
	if over.Rewrite {
		out.Rewrite = true
	}
	if !over.Rerank {
		out.Rerank = false
	}
	if !over.Lexical {
		out.Lexical = false
	}
	if over.Source != "" {
		out.Source = over.Source
	}
	return out
}
