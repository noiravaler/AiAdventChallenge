// HTTP API анализа нарезки индекса: две стратегии chunking нарезают одни и
// те же документы, для каждой считаются структурные метрики (разрывы
// предложений/таблиц/списков/функций, чанки без контекста), обе версии
// индекса сохраняются в отдельные файлы SQLite. Третий шаг — интерпретация
// метрик выбранной LLM-моделью по кнопке из UI: работает только после
// первого шага (метрики кэшируются в памяти сервера).
package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/indexer"
)

// StrategyAnalysis — результат анализа одной стратегии.
type StrategyAnalysis struct {
	indexer.ChunkAnalysis
	StorePath     string `json:"store_path"`
	Dim           int    `json:"dim"`
	BuildDuration string `json:"build_duration"`
}

// IndexAnalysis — полный результат первого шага (обе стратегии).
type IndexAnalysis struct {
	GeneratedAt string             `json:"generated_at"`
	Docs        string             `json:"docs"`
	Model       string             `json:"model"`
	Strategies  []StrategyAnalysis `json:"strategies"`
}

// analyzeStrategies — фиксированный порядок стратегий для сравнения.
var analyzeStrategies = []string{"structure", "fixed"}

// handleIndexAnalyze (POST /api/index/analyze) — первый шаг: нарезка docs
// обеими стратегиями, метрики каждой и сохранение обеих версий индекса
// (index-structure.db и index-fixed.db). Результат кэшируется для LLM-шага.
func (s *Server) handleIndexAnalyze(w http.ResponseWriter, r *http.Request) {
	docs := s.cfg.IndexDocs
	if !indexer.DirHasTextFiles(docs) {
		http.Error(w, fmt.Sprintf("в папке %s нет текстовых файлов — добавьте документы и повторите", docs), http.StatusBadRequest)
		return
	}
	embedder := indexer.NewEmbedder(s.cfg.BaseURL, s.cfg.APIKey, s.cfg.EmbedModel, s.cfg.Timeout)
	base := indexer.Options{
		Strategy: s.cfg.IndexStrategy,
		Size:     s.cfg.IndexChunkSize,
		Overlap:  s.cfg.IndexChunkOverlap,
	}
	srcs, err := indexer.LoadSource(docs)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	out := IndexAnalysis{
		GeneratedAt: time.Now().Format(time.RFC3339),
		Docs:        docs,
		Model:       s.cfg.EmbedModel,
	}
	for _, strategy := range analyzeStrategies {
		opts := base
		opts.Strategy = strategy
		chunker, err := indexer.NewChunker(strategy, opts)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		chunks := indexerChunckerCollect(chunker, srcs)
		ca := indexer.AnalyzeChunks(chunks)

		// Версия индекса с эмбеддингами — отдельный файл на стратегию.
		storePath := "index-" + strategy + ".db"
		store, err := indexer.OpenStore("sqlite", storePath)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		p := indexer.NewPipeline(embedder, store, opts)
		res, err := p.Build(r.Context(), docs)
		store.Close()
		if err != nil {
			http.Error(w, "сборка "+strategy+": "+err.Error(), http.StatusInternalServerError)
			return
		}
		out.Strategies = append(out.Strategies, StrategyAnalysis{
			ChunkAnalysis: ca,
			StorePath:     storePath,
			Dim:           res.Dim,
			BuildDuration: res.Duration,
		})
	}

	s.idxMu.Lock()
	s.idxAnalysis = &out
	s.idxMu.Unlock()
	writeJSON(w, out)
}

// indexerChunckerCollect нарезает все источники чанкером стратегии.
func indexerChunckerCollect(chunker indexer.Chunker, srcs []indexer.Source) []indexer.Chunk {
	var chunks []indexer.Chunk
	for _, src := range srcs {
		chunks = append(chunks, chunker.Chunk(src)...)
	}
	return chunks
}

// handleIndexAnalyzeLLM (POST /api/index/analyze/llm) — второй шаг: выбранная
// модель получает метрики из кэша и возвращает сравнение стратегий с
// рекомендацией. Без выполненного первого шага — 409.
func (s *Server) handleIndexAnalyzeLLM(w http.ResponseWriter, r *http.Request) {
	s.idxMu.Lock()
	a := s.idxAnalysis
	s.idxMu.Unlock()
	if a == nil {
		http.Error(w, "сначала запустите анализ нарезки (кнопка «Анализ нарезки»)", http.StatusConflict)
		return
	}
	metrics, err := json.MarshalIndent(a, "", "  ")
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	system := "Ты — внимательный аналитик пайплайна RAG-индексации. Отвечай по-русски, " +
		"структурировано и кратко. Используй только цифры из переданного JSON — ничего не выдумывай."
	user := "Ниже — метрики нарезки одних и тех же документов папки " + a.Docs + " двумя стратегиями chunking.\n\n" +
		"Смысл метрик:\n" +
		"- chunks/avg_size/min_size/max_size — число чанков и размеры в символах;\n" +
		"- broken_sentences — чанк обрывается посреди предложения/абзаца (проза);\n" +
		"- broken_tables — markdown-таблица разрезана границей чанка;\n" +
		"- broken_lists — пункт списка оторван от продолжения;\n" +
		"- broken_functions — код обрезан внутри тела (незакрытые скобки или фенс);\n" +
		"- no_header_context — чанк продолжает мысль без заголовочного контекста;\n" +
		"- no_code_signature — кусок кода без сигнатуры функции/класса;\n" +
		"- store_path — файл, куда сохранена версия индекса этой стратегии.\n\n" +
		"Задача:\n" +
		"1) кратко прокомментируй результаты каждой стратегии;\n" +
		"2) сравни стратегии: число и размер чанков, сумма дефектов, что важнее для поиска;\n" +
		"3) дай итоговую рекомендацию: какую стратегию использовать для этой папки и почему.\n\n" +
		"Метрики:\n```json\n" + string(metrics) + "\n```"

	msgs := []api.Message{api.SystemMessage(system), api.UserMessage(user)}
	model := s.currentModel()
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Minute)
	defer cancel()
	content, _, err := s.clientFor(model).ChatToolCalls(ctx, model, msgs, 0)
	if err != nil {
		http.Error(w, "модель: "+err.Error(), http.StatusBadGateway)
		return
	}
	writeJSON(w, map[string]any{"text": content, "model": model})
}
