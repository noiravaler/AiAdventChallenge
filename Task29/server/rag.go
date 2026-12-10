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
	"fmt"
	"log"
	"sort"

	"ai-chat-go/api"
	"ai-chat-go/indexer"
)

// ragResult — итог двухступенчатого поиска: вопрос, поисковый запрос
// (после восстановления из истории и/или переформулировки), выдача первой
// ступени (гибрид вектор+лексика, top-K до) и финальная выдача (после
// реранкера, порога и топ-K после).
type ragResult struct {
	Question  string
	Query     string
	Rewritten bool
	// Condensed — вопрос восстановлен из истории диалога (ступень condense):
	// неполный вопрос («а как это настроить?») дополнен репликами диалога и
	// превращён в самостоятельный поисковый запрос. Replicas — сколько
	// последних реплик ушло модели.
	Condensed  bool
	Replicas   int
	RewriteErr string
	Stage1     []indexer.Hit
	Final      []indexer.Hit
	Rerank     rerankHitInfo
}

// ragEnabled reports whether RAG augmentation is on: глобально (AI_RAG=1)
// или перекрыто флагом запроса (поле "rag" из тумблера UI; nil — не задан).
func (s *Server) ragEnabled(override *bool) bool {
	if override != nil {
		return *override
	}
	return s.cfg.Rag
}

// ragOverrides — перекрытия ступеней поиска из запроса (тумблеры UI):
// nil — брать значение конфига, иначе — значение тумблера/ползунка.
// MaxChars — бюджет контекста в символах (ползунок A/B-замеров: раннер
// контрольных вопросов гоняет один вопрос под разными бюджетами без
// мутации общего конфига).
type ragOverrides struct {
	Rerank   *bool   // второй этап (реранкер)
	Lexical  *bool   // лексический поиск в гибриде
	Rewrite  *bool   // переформулировка запроса
	History  *int    // N последних реплик диалога для восстановления вопроса (0 — выкл)
	MaxChars *int    // бюджет контекста (0 → конфиг; отрицательный — не задан)
	Prompt   *string // шаблон инструкции аугментации ("default"/"compact"/"strict"; пустая строка/nil → default)
}

// resolve — перекрытие или конфиг.
func resolve(ov *bool, cfgVal bool) bool {
	if ov != nil {
		return *ov
	}
	return cfgVal
}

// resolveInt — перекрытие или конфиг (числовые ползунки).
func resolveInt(ov *int, cfgVal int) int {
	if ov != nil {
		return *ov
	}
	return cfgVal
}

// ragRetrieve ищет чанки, релевантные вопросу. Пайплайн двухступенчатый:
//
//	вопрос → (опц.) восстановление из истории (condense, N реплик) и/или
//	переформулировка моделью → поиск
//	(вектор, либо гибрид вектор + FTS5/BM25 через RRF) → top-K до (recall) →
//	реранкер (отдельная модель qwen3-reranker-4b) → порог → top-K после.
//
// history — реплики диалога ДО нового вопроса (без него, системные
// сообщения отфильтровываются в historyTail). Ступени переключаются
// конфигом и перекрытиями из запроса (тумблеры и ползунок UI). При
// replicas > 0 ступень condense заменяет отдельную переформулировку: один
// вызов модели восстанавливает полный вопрос и сразу выдаёт поисковый
// запрос. Любая ошибка поиска/реранкинга деградирует к предыдущей ступени:
// RAG не должен ломать ответы. Пустой индекс отрабатывает без сетевого
// вызова эмбеддингов. Возвращается поисковый запрос (он мог быть
// восстановлен/переписан), выдача первой ступени и итоговая выдача.
func (s *Server) ragRetrieve(ctx context.Context, question string, history []api.Message, ov ragOverrides) (ragResult, error) {
	res := ragResult{Question: question, Query: question}

	store, err := indexer.OpenStore(s.cfg.IndexStore, s.cfg.IndexDB)
	if err != nil {
		return res, err
	}
	defer store.Close()
	if st, err := store.Stats(); err == nil && st.Chunks == 0 {
		return res, nil // индекс ещё не построен — эмбеддинг не нужен
	} else if err == nil && st.Model != "" && st.Model != s.currentEmbedModel() {
		return res, fmt.Errorf("индекс построен моделью %s, а выбрана %s — пересоберите индекс", st.Model, s.currentEmbedModel())
	}
	embedder := s.embedder()

	// Ступень 0: восстановление полного вопроса из истории диалога
	// (condense, N последних реплик) — неполный вопрос нельзя отправлять
	// в поиск «как есть», искать не по чему. Тот же вызов модели сразу
	// переформулирует вопрос в поисковый запрос. Без истории (replicas=0)
	// действует прежняя переформулировка голого вопроса.
	replicas := resolveInt(ov.History, s.cfg.RewriteHistory)
	switch {
	case replicas > 0 && len(history) > 0:
		if q, err := s.condenseQuery(ctx, question, history, replicas); err == nil && q != "" {
			res.Query, res.Rewritten = q, true
			res.Condensed, res.Replicas = true, replicas
		} else if err != nil {
			log.Printf("rag: восстановление вопроса пропущено: %v", err)
			res.RewriteErr = err.Error()
		}
	case resolve(ov.Rewrite, s.cfg.Rewrite):
		if q, err := s.rewriteQuery(ctx, question); err == nil && q != "" {
			res.Query, res.Rewritten = q, true
		} else if err != nil {
			log.Printf("rag: переформулировка пропущена: %v", err)
			res.RewriteErr = err.Error()
		}
	}

	// Ступень 1: векторный поиск, либо гибрид с лексическим (FTS5/BM25).
	before := s.cfg.RagTopKBefore
	if before <= 0 {
		before = 10
	}
	p := indexer.NewPipeline(embedder, store, indexer.Options{
		Strategy: s.cfg.IndexStrategy,
		Size:     s.cfg.IndexChunkSize,
		Overlap:  s.cfg.IndexChunkOverlap,
	})
	var hits []indexer.Hit
	if resolve(ov.Lexical, true) {
		hits, err = p.QueryHybrid(ctx, res.Query, before, nil)
	} else {
		hits, err = p.Query(ctx, res.Query, before, nil)
	}
	if err != nil {
		return res, err
	}
	res.Stage1 = hits

	// Ступень 2: реранкер — отдельная модель переприсваивает score по паре
	// «запрос-документ»; порог отсекает нерелевантные, топ-K после — финал.
	after := s.cfg.RagTopKAfter
	if after <= 0 {
		after = s.cfg.RagTopK
	}
	if after <= 0 {
		after = s.cfg.IndexTopK
	}
	lex := resolve(ov.Lexical, true)
	res.Final, res.Rerank = s.rerankHits(ctx, res.Query, hits, after, resolve(ov.Rerank, s.cfg.Rerank))
	// Порог релевантности без реранкера: действует прежний cosine-порог
	// (AI_RAG_MIN_SCORE), как в POST /api/search. Применяется только в
	// чисто векторном режиме: у хитов гибрида шкалы несопоставимы (RRF,
	// BM25), а у чисто лексических хитов cosine нет вовсе — считать их
	// «нерелевантными» по cosine было бы ошибкой. С реранкером порог уже
	// отработал (RerankMinScore) — повторная фильтрация не нужна.
	if !res.Rerank.Enabled && !lex && s.cfg.RagMinScore > 0 {
		filtered := make([]indexer.Hit, 0, len(res.Final))
		for _, h := range res.Final {
			if h.Cosine >= float32(s.cfg.RagMinScore) {
				filtered = append(filtered, h)
			}
		}
		res.Final = filtered
	}
	return res, nil
}

// rerankHitInfo — сводка ступени реранкинга для панели «Детали» и API.
type rerankHitInfo struct {
	Enabled  bool    `json:"enabled"`
	Model    string  `json:"model,omitempty"`
	MinScore float64 `json:"min_score,omitempty"`
	Before   int     `json:"before"`             // сколько пришло на вход
	After    int     `json:"after"`              // сколько осталось после порога
	Filtered int     `json:"filtered,omitempty"` // сколько отсёк порог
	Error    string  `json:"error,omitempty"`    // деградация к первой ступени
}

// rerankHits — второй этап поиска: реранкер-модель (строго один вариант
// второго этапа). docs реранку в том же порядке, что и hits, — собираем
// по Index. Порог AI_RERANK_MIN_SCORE применяется к relevance_score.
// enabled=false — ступень пропускается (после — первые after хитов первой
// ступени). Ошибка реранкера не прерывает цепочку: возвращаем первые after
// хитов первой ступени (порядок RRF) с пометкой в info.Error.
func (s *Server) rerankHits(ctx context.Context, query string, hits []indexer.Hit, after int, enabled bool) ([]indexer.Hit, rerankHitInfo) {
	info := rerankHitInfo{Enabled: true, Before: len(hits)}
	if len(hits) == 0 {
		return nil, info
	}
	if !enabled {
		info.Enabled = false
		info.After = minInt(after, len(hits))
		return hits[:info.After], info
	}
	info.Model = s.currentRerankModel()
	info.MinScore = s.cfg.RerankMinScore

	rr := indexer.NewReranker(s.cfg.BaseURL, s.cfg.APIKey, info.Model, s.cfg.Timeout)
	docs := make([]string, len(hits))
	for i, h := range hits {
		docs[i] = h.Text
	}
	scored, err := rr.Rerank(ctx, query, docs)
	if err != nil {
		log.Printf("rag: реранкер недоступен (%v) — порядок первой ступени", err)
		info.Error = err.Error()
		info.After = minInt(after, len(hits))
		return hits[:info.After], info
	}
	byIndex := map[int]float32{}
	for _, r := range scored {
		byIndex[r.Index] = r.Score
	}
	out := make([]indexer.Hit, 0, len(hits))
	for i, h := range hits {
		if score, ok := byIndex[i]; ok {
			h.Score = score // итоговый score ступени 2 — relevance_score
		}
		out = append(out, h)
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Score > out[j].Score })

	min := float32(s.cfg.RerankMinScore)
	if min > 0 {
		filtered := make([]indexer.Hit, 0, len(out))
		for _, h := range out {
			if h.Score >= min {
				filtered = append(filtered, h)
			}
		}
		info.Filtered = len(out) - len(filtered)
		out = filtered
	}
	if len(out) > after {
		out = out[:after]
	}
	info.After = len(out)
	return out, info
}

// minInt returns the smaller of a and b.
func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// maxInt returns the larger of a and b.
func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// ragAugment — шаг RAG для handleChat: ищет чанки по вопросу и возвращает
// дополненный текст вопроса для модели (или исходный вопрос, если чанков
// нет). history — реплики диалога ДО нового вопроса (для ступени condense).
// Перекрытия тумблеров и ползунка UI применяются к ступеням поиска.
// Возвращает также данные о поиске для панели «Детали».
func (s *Server) ragAugment(ctx context.Context, question string, history []api.Message, ov ragOverrides) (string, map[string]any) {
	info := map[string]any{"enabled": true, "query": question, "question": question}
	// Какая модель и endpoint строят векторы (панель «Детали»): в Task28
	// эмбеддинги локальные (Ollama), reserved-модели остаются на Polza.
	info["embed"] = map[string]any{
		"model":    s.currentEmbedModel(),
		"endpoint": s.embedEndpoint(),
	}
	res, err := s.ragRetrieve(ctx, question, history, ov)
	if err != nil {
		log.Printf("rag: поиск пропущен: %v", err)
		info["error"] = err.Error()
		info["hits"] = []any{}
		return question, info
	}
	if res.Query != res.Question {
		info["query"] = res.Query
	}
	info["rewrite"] = map[string]any{
		"enabled":   resolve(ov.Rewrite, s.cfg.Rewrite),
		"rewritten": res.Rewritten,
		"query":     res.Query,
		"error":     res.RewriteErr,
		// Восстановление из истории: неполный вопрос → самостоятельный.
		"condensed": res.Condensed,
		"replicas":  res.Replicas,
	}
	info["lex"] = resolve(ov.Lexical, true) // подпись ступени 1 в UI
	info["stage1"] = ragHitList(res.Stage1)
	rr := res.Rerank
	info["rerank"] = map[string]any{
		"enabled":   rr.Enabled,
		"model":     rr.Model,
		"min_score": rr.MinScore,
		"before":    rr.Before,
		"after":     rr.After,
		"filtered":  rr.Filtered,
		"error":     rr.Error,
	}
	info["hits"] = ragHitList(res.Final)
	if len(res.Final) == 0 {
		// Релевантность ниже порога: вопрос модели не уходит «как есть» —
		// ассистент обязан ответить «не знаю» и попросить уточнение.
		// Выдаём принудительную инструкцию NoAnswerPrompt (indexer).
		info["note"] = "релевантных чанков не найдено (релевантность ниже порога) — модели предписано ответить «не знаю» и попросить уточнение"
		info["no_answer"] = true
		info["chunks"] = 0
		info["context_chars"] = 0
		return indexer.NoAnswerPrompt(question), info
	}
	info["chunks"] = len(res.Final)
	info["context_chars"] = contextChars(res.Final)
	// Бюджет контекста: перекрытие запроса (A/B-замеры) или конфиг.
	maxChars := s.cfg.RagMaxChars
	if ov.MaxChars != nil && *ov.MaxChars > 0 {
		maxChars = *ov.MaxChars
	}
	promptVariant := s.cfg.PromptVariant
	if ov.Prompt != nil {
		promptVariant = *ov.Prompt
	}
	augmented, ctxStats := indexer.AugmentedQuestionStatsV(question, res.Final, maxChars, promptVariant)
	// Сводка сборки контекста (Task28: управление контекстом): сколько
	// чанков вошло/выброшено/обрезано, объём в символах и оценка в токенах.
	info["context"] = ctxStats
	info["context_tokens"] = ctxStats.ContextTokens
	info["augmented_tokens"] = indexer.EstimateTokens(augmented)
	return augmented, info
}

// ragHitList — компактная сводка найденных чанков (источник, раздел, score
// ступени, cosine/BM25/ранги ступеней, размер) для панели «Детали».
func ragHitList(hits []indexer.Hit) []map[string]any {
	list := make([]map[string]any, 0, len(hits))
	for _, h := range hits {
		list = append(list, map[string]any{
			"id":       h.ID,
			"source":   h.Meta.Source,
			"section":  h.Meta.Section,
			"score":    h.Score,
			"cosine":   h.Cosine,
			"bm25":     h.BM25,
			"vec_rank": h.VecRank,
			"lex_rank": h.LexRank,
			"chars":    len([]rune(h.Text)),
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
