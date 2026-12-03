// RAG-ответы: автопоиск релевантных чанков по вопросу пользователя и
// объединение их с вопросом перед запросом к модели. Цепочка:
// вопрос → поиск в индексе (indexer.Pipeline.Query) → отсечка по порогу
// релевантности → дополненная копия вопроса (indexer.AugmentedQuestion) → LLM.
// Хранилище открывается на каждый запрос (как в handleIndexSearch) — индекс
// можно пересобрать без перезапуска приложения. Любая ошибка поиска
// деградирует к обычному чату: RAG не должен ломать ответы.
package server

import (
	"context"
	"encoding/json"
	"log"

	"ai-chat-go/api"
	"ai-chat-go/indexer"
)

// ragEnabled reports whether RAG augmentation is on: глобально (AI_RAG=1)
// или перекрыто флагом запроса (поле "rag" из тумблера UI; nil — не задан).
func (s *Server) ragEnabled(override *bool) bool {
	if override != nil {
		return *override
	}
	return s.cfg.Rag
}

// ragRetrieve ищет чанки, релевантные вопросу: top-K из конфига
// (AI_RAG_TOPK, иначе AI_INDEX_TOPK) с отсечкой по порогу AI_RAG_MIN_SCORE.
// Пустой индекс отрабатывает без сетевого вызова эмбеддингов.
func (s *Server) ragRetrieve(ctx context.Context, question string) ([]indexer.Hit, error) {
	store, err := indexer.OpenStore(s.cfg.IndexStore, s.cfg.IndexDB)
	if err != nil {
		return nil, err
	}
	defer store.Close()
	if st, err := store.Stats(); err == nil && st.Chunks == 0 {
		return nil, nil // индекс ещё не построен — эмбеддинг не нужен
	}
	embedder := indexer.NewEmbedder(s.cfg.BaseURL, s.cfg.APIKey, s.cfg.EmbedModel, s.cfg.Timeout)
	topK := s.cfg.RagTopK
	if topK <= 0 {
		topK = s.cfg.IndexTopK
	}
	p := indexer.NewPipeline(embedder, store, indexer.Options{
		Strategy: s.cfg.IndexStrategy,
		Size:     s.cfg.IndexChunkSize,
		Overlap:  s.cfg.IndexChunkOverlap,
	})
	hits, err := p.Query(ctx, question, topK, nil)
	if err != nil {
		return nil, err
	}
	min := float32(s.cfg.RagMinScore)
	if min <= 0 {
		return hits, nil
	}
	out := make([]indexer.Hit, 0, len(hits))
	for _, h := range hits {
		if h.Score >= min {
			out = append(out, h)
		}
	}
	return out, nil
}

// ragAugment — шаг RAG для handleChat: ищет чанки по вопросу и возвращает
// дополненный текст вопроса для модели (или исходный вопрос, если чанков
// нет). Возвращает также данные о поиске для панели «Детали».
func (s *Server) ragAugment(ctx context.Context, question string) (string, map[string]any) {
	info := map[string]any{"enabled": true, "query": question}
	hits, err := s.ragRetrieve(ctx, question)
	if err != nil {
		log.Printf("rag: поиск пропущен: %v", err)
		info["error"] = err.Error()
		info["hits"] = []any{}
		return question, info
	}
	info["hits"] = ragHitList(hits)
	if len(hits) == 0 {
		info["note"] = "релевантных чанков не найдено — вопрос ушёл модели без контекста"
		return question, info
	}
	info["chunks"] = len(hits)
	info["context_chars"] = contextChars(hits)
	return indexer.AugmentedQuestion(question, hits, s.cfg.RagMaxChars), info
}

// ragHitList — компактная сводка найденных чанков (источник, раздел, score,
// размер) для панели «Детали».
func ragHitList(hits []indexer.Hit) []map[string]any {
	list := make([]map[string]any, 0, len(hits))
	for _, h := range hits {
		list = append(list, map[string]any{
			"id":      h.ID,
			"source":  h.Meta.Source,
			"section": h.Meta.Section,
			"score":   h.Score,
			"chars":   len([]rune(h.Text)),
		})
	}
	return list
}

// contextChars считает суммарный объём текстов чанков в символах.
func contextChars(hits []indexer.Hit) int {
	n := 0
	for _, h := range hits {
		n += len([]rune(h.Text))
	}
	return n
}

// augmentLastUserMessage заменяет текст последнего пользовательского
// сообщения в копии истории на дополненный контекстом вариант. Сама история
// (s.hist) не меняется — в ней остаётся чистый вопрос.
func augmentLastUserMessage(messages []api.Message, augmented string) {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			messages[i].Content = augmented
			return
		}
	}
}

// setRag stores the last chat run's RAG search info as compact JSON for the
// "Детали" panel. Must be called without holding s.mu (it acquires it).
func (s *Server) setRag(d map[string]any) {
	if d == nil {
		return
	}
	b, err := json.Marshal(d)
	if err != nil {
		return
	}
	s.mu.Lock()
	s.lastRag = string(b)
	s.mu.Unlock()
}

// clearRag resets the stored RAG info at the start of a chat request.
func (s *Server) clearRag() {
	s.mu.Lock()
	s.lastRag = ""
	s.mu.Unlock()
}
