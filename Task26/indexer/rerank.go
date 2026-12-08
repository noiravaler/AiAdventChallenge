// Второй этап поиска — реранкер (отдельная модель qwen3-reranker-4b).
// Векторный поиск даёт быстрый recall (top-K до), реранкер переприсваивает
// score по паре «запрос-документ» через /v1/rerank (Cohere/Jina-совместимый
// формат GPUStack) — после него отсекаются нерелевантные чанки и берётся
// top-K после. Ошибка реранкера не ломает поиск: caller деградирует к
// порядку первой ступени.
package indexer

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Reranker re-scores documents against a query via a /rerank endpoint.
type Reranker struct {
	baseURL string
	apiKey  string
	model   string
	client  *http.Client
}

// NewReranker creates a rerank client; timeout bounds one HTTP request.
func NewReranker(baseURL, apiKey, model string, timeout time.Duration) *Reranker {
	return &Reranker{
		baseURL: strings.TrimRight(baseURL, "/"),
		apiKey:  apiKey,
		model:   model,
		client:  &http.Client{Timeout: timeout},
	}
}

// Model returns the reranker model name.
func (r *Reranker) Model() string { return r.model }

type rerankRequest struct {
	Model     string   `json:"model"`
	Query     string   `json:"query"`
	Documents []string `json:"documents"`
	TopN      int      `json:"top_n,omitempty"`
}

type rerankResponse struct {
	Results []struct {
		Index          int     `json:"index"`
		RelevanceScore float32 `json:"relevance_score"`
	} `json:"results"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error"`
}

// RerankHit is one re-scored document: position in the input list and the
// model's relevance score (0..1, больше — релевантнее).
type RerankHit struct {
	Index int     `json:"index"`
	Score float32 `json:"score"`
}

// Rerank scores every document against the query. Результат может прийти
// не по порядку и не в полном составе — caller собирает по Index.
// Транзиентные сбои (сеть, 429 rate limit, 5xx) повторяются один раз —
// тем же правилом, что и в эмбеддингах.
func (r *Reranker) Rerank(ctx context.Context, query string, documents []string) ([]RerankHit, error) {
	if len(documents) == 0 {
		return nil, nil
	}
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(700 * time.Millisecond):
			}
		}
		hits, err := r.tryRerank(ctx, query, documents)
		if err == nil {
			return hits, nil
		}
		lastErr = err
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
	}
	return nil, lastErr
}

func (r *Reranker) tryRerank(ctx context.Context, query string, documents []string) ([]RerankHit, error) {
	body, err := json.Marshal(rerankRequest{Model: r.model, Query: query, Documents: documents})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, r.baseURL+"/rerank", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if r.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+r.apiKey)
	}
	resp, err := r.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("rerank запрос: %w", err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return nil, fmt.Errorf("rerank ответ: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		var eb rerankResponse
		_ = json.Unmarshal(raw, &eb)
		if eb.Error != nil && eb.Error.Message != "" {
			return nil, fmt.Errorf("rerank %d: %s", resp.StatusCode, eb.Error.Message)
		}
		return nil, fmt.Errorf("rerank: HTTP %d: %s", resp.StatusCode, clipText(string(raw), 200))
	}
	var parsed rerankResponse
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, fmt.Errorf("rerank: разбор ответа: %w", err)
	}
	out := make([]RerankHit, 0, len(parsed.Results))
	for _, res := range parsed.Results {
		if res.Index < 0 || res.Index >= len(documents) {
			return nil, fmt.Errorf("rerank: некорректный index %d (документов %d)", res.Index, len(documents))
		}
		out = append(out, RerankHit{Index: res.Index, Score: res.RelevanceScore})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("rerank: пустой ответ")
	}
	return out, nil
}
