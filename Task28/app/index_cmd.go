// Одноразовые режимы индексации (пакет indexer): построение индекса и поиск
// по готовому индексу. Источник всегда один — папка docs (AI_INDEX_DOCS):
// код и прочие файлы приложения в индекс не попадают. Вызываются из run()
// до старта чата, приложение после них завершается — как и режим разового
// запроса.
package main

import (
	"context"
	"fmt"
	"os"
	"strings"

	"ai-chat-go/config"
	"ai-chat-go/indexer"
	"ai-chat-go/tools"
)

// indexModeRequested reports whether any of the one-shot index modes
// (-index-build, -index-search) was requested.
func indexModeRequested(indexBuild bool, indexSearch string) bool {
	return indexBuild || strings.TrimSpace(indexSearch) != ""
}

// runIndexMode строит индекс из папки docs (если указан -index-build) и/или
// ищет по нему (если указан -index-search), печатая результат в консоль.
func runIndexMode(cfg config.Config, opts indexer.Options, storeKind, dbPath string, build bool, query string, topK int) error {
	embedder := indexer.NewEmbedder(cfg.BaseURL, cfg.APIKey, cfg.EmbedModel, cfg.Timeout).WithBatch(cfg.EmbedBatch)
	store, err := indexer.OpenStore(storeKind, dbPath)
	if err != nil {
		return err
	}
	defer store.Close()
	p := indexer.NewPipeline(embedder, store, opts)

	if build {
		if !indexer.DirHasTextFiles(cfg.IndexDocs) {
			fmt.Printf("В папке %s нет текстовых файлов — индексировать нечего.\nДобавьте документы (.md, .txt, …) и повторите.\n", cfg.IndexDocs)
		} else {
			res, err := p.Build(context.Background(), cfg.IndexDocs)
			if err != nil {
				return err
			}
			fmt.Printf("Индекс построен из %s: %d файл(ов) → %d чанков, dim=%d, стратегия %s, время %s\n",
				cfg.IndexDocs, res.Sources, res.Chunks, res.Dim, res.Strategy, res.Duration)
			for _, si := range res.PerSource {
				fmt.Printf("  • %s: %d чанков\n", si.Source, si.Chunks)
			}
			fmt.Printf("Хранилище: %s (%s) | модель эмбеддингов: %s\n", store.Name(), dbPath, cfg.EmbedModel)
		}
	}

	if query = strings.TrimSpace(query); query != "" {
		if !build {
			if _, err := os.Stat(dbPath); err != nil {
				return fmt.Errorf("индекс %s не найден — сначала постройте его: -index-build (или кнопкой «Пересобрать индекс» в интерфейсе)", dbPath)
			}
		}
		hits, err := p.Query(context.Background(), query, topK, nil)
		if err != nil {
			return err
		}
		fmt.Printf("Поиск %q (top %d, хранилище %s):\n", query, topK, store.Name())
		if len(hits) == 0 {
			fmt.Println("  ничего не найдено")
		} else {
			fmt.Println(indexer.FormatHits(hits, 300))
		}
	}
	return nil
}

// installIndexSearch подключает инструмент search_index к чату: модель
// сможет искать по локальному индексу документов (RAG). Хранилище открывается
// на каждый вызов — индекс можно перестроить, не перезапуская приложение.
func installIndexSearch(cfg config.Config) {
	embedder := indexer.NewEmbedder(cfg.BaseURL, cfg.APIKey, cfg.EmbedModel, cfg.Timeout).WithBatch(cfg.EmbedBatch)
	tools.SetIndexSearch(func(ctx context.Context, query string, k int) (string, error) {
		store, err := indexer.OpenStore(cfg.IndexStore, cfg.IndexDB)
		if err != nil {
			return "", err
		}
		defer store.Close()
		p := indexer.NewPipeline(embedder, store, indexer.Options{
			Strategy: cfg.IndexStrategy,
			Size:     cfg.IndexChunkSize,
			Overlap:  cfg.IndexChunkOverlap,
		})
		hits, err := p.Query(ctx, query, k, nil)
		if err != nil {
			return "", err
		}
		if len(hits) == 0 {
			return "по запросу ничего не найдено; возможно, индекс ещё не построен — добавьте документы в папку docs и нажмите «Пересобрать индекс» в интерфейсе", nil
		}
		return indexer.FormatHits(hits, 600), nil
	})
}
