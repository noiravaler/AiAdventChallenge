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
	"os"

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
// strategies — по каждой стратегии нарезки своя детализация: чанки, время
// индексации (duration из index_meta, пишется при сборке), время обновления
// и свой реестр источников.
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
	writeJSON(w, struct {
		*indexer.Stats
		Strategy   string            `json:"strategy"` // активная стратегия (из конфига)
		Strategies []StrategyVersion `json:"strategies"`
	}{&st, s.cfg.IndexStrategy, s.strategyVersions(&st)})
}

// StrategyVersion — секция статуса по одной стратегии нарезки. Для активной
// стратегии данные берутся из основного индекса (актуален после
// «⟳ Пересобрать индекс»), для остальных — из файлов index-<strategy>.db,
// которые создаёт шаг «1 · Анализ нарезки» блока «Анализ индексации».
// Не собранная версия помечается exists:false; Duration — время индексации,
// сохранённое в index_meta при последней сборке.
type StrategyVersion struct {
	Strategy string               `json:"strategy"`
	Exists   bool                 `json:"exists"`
	Path     string               `json:"path,omitempty"`
	Chunks   int                  `json:"chunks,omitempty"`
	Sources  int                  `json:"sources,omitempty"`
	Dim      int                  `json:"dim,omitempty"`
	Model    string               `json:"model,omitempty"`
	Updated  string               `json:"updated_at,omitempty"`
	Duration string               `json:"duration,omitempty"`
	List     []indexer.SourceInfo `json:"sources_list,omitempty"`
}

// strategyVersions сводит обе версии индекса (structure и fixed); файл версии
// открывается только на чтение статистики и сразу закрывается.
func (s *Server) strategyVersions(main *indexer.Stats) []StrategyVersion {
	out := make([]StrategyVersion, 0, 2)
	for _, strategy := range analyzeStrategies {
		v := StrategyVersion{Strategy: strategy}
		if strategy == s.cfg.IndexStrategy && main != nil && main.Chunks > 0 {
			// Активная стратегия — данные основного индекса.
			v.Exists, v.Path = true, main.Path
			v.Chunks, v.Sources, v.Dim, v.Model = main.Chunks, main.Sources, main.Dim, main.Model
			v.Updated, v.Duration, v.List = main.Updated, main.Duration, main.List
		} else {
			path := "index-" + strategy + ".db"
			if _, err := os.Stat(path); err == nil {
				if store, err := indexer.OpenStore("sqlite", path); err == nil {
					if st, err := store.Stats(); err == nil && st.Chunks > 0 {
						v.Exists, v.Path = true, path
						v.Chunks, v.Sources, v.Dim, v.Model = st.Chunks, st.Sources, st.Dim, st.Model
						v.Updated, v.Duration, v.List = st.Updated, st.Duration, st.List
					}
					store.Close()
				}
			}
		}
		out = append(out, v)
	}
	return out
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
