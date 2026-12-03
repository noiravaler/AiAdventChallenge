// HTTP API пайплайна индексации (пакет indexer): пересборка индекса из папки
// docs (AI_INDEX_DOCS — единственный источник, путь из запроса не
// принимается), статус индекса и поиск top-k по запросу. Обработчики
// stateless: хранилище открывается на каждый запрос — индекс можно
// перестроить и тут же искать по свежей версии.
package server

import (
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
	embedder := indexer.NewEmbedder(s.cfg.BaseURL, s.cfg.APIKey, s.cfg.EmbedModel, s.cfg.Timeout)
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
// {"query": "...", "k": 5, "source": "docs"} → top-k фрагментов с score.
// Необязательный source ограничивает поиск одним источником (SQL-фильтр
// по метаданным до сравнения векторов).
func (s *Server) handleIndexSearch(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Query  string `json:"query"`
		K      int    `json:"k"`
		Source string `json:"source"`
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
	p, closeStore, err := s.indexPipeline(indexer.Options{}, "")
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	defer closeStore()

	var filter func(indexer.Metadata) bool
	if src := in.Source; src != "" {
		filter = func(m indexer.Metadata) bool { return m.Source == src }
	}
	hits, err := p.Query(r.Context(), in.Query, in.K, filter)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	writeJSON(w, map[string]any{
		"query": in.Query,
		"hits":  hits,
		"text":  indexer.FormatHits(hits, 600),
	})
}
