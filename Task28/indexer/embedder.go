package indexer

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"time"
)

// defaultBatchSize — сколько текстов уходит в один запрос /embeddings.
const defaultBatchSize = 32

// Embedder talks to an OpenAI-compatible /embeddings endpoint. Вектора
// нормализуются (L2) прямо здесь: тогда cosine similarity превращается в
// скалярное произведение и поиск по индексу — чистая арифметика.
type Embedder struct {
	baseURL string
	apiKey  string
	model   string
	batch   int
	client  *http.Client
}

// NewEmbedder creates an embeddings client; timeout bounds one HTTP request.
func NewEmbedder(baseURL, apiKey, model string, timeout time.Duration) *Embedder {
	return &Embedder{
		baseURL: strings.TrimRight(baseURL, "/"),
		apiKey:  apiKey,
		model:   model,
		batch:   defaultBatchSize,
		client:  &http.Client{Timeout: timeout},
	}
}

// WithBatch задаёт размер батча (0 — без изменений). Провайдеры с лимитами
// на размер запроса (например, reserved-модели на Polza) требуют меньших
// батчей: один текст на запрос вместо defaultBatchSize.
func (e *Embedder) WithBatch(n int) *Embedder {
	if n > 0 {
		e.batch = n
	}
	return e
}

// Model returns the embedding model name.
func (e *Embedder) Model() string { return e.model }

type embeddingRequest struct {
	Model string   `json:"model"`
	Input []string `json:"input"`
}

type embeddingResponse struct {
	Data []struct {
		Index     int       `json:"index"`
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error"`
}

// EmbedOne returns the normalized vector for one text.
func (e *Embedder) EmbedOne(ctx context.Context, text string) ([]float32, error) {
	vecs, err := e.Embed(ctx, []string{text})
	if err != nil {
		return nil, err
	}
	if len(vecs) == 0 {
		return nil, fmt.Errorf("пустой ответ embeddings")
	}
	return vecs[0], nil
}

// Embed returns a normalized vector per input text, batching the requests
// (по defaultBatchSize текстов на вызов — меньше overhead, чем по одному).
func (e *Embedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for start := 0; start < len(texts); start += e.batch {
		end := start + e.batch
		if end > len(texts) {
			end = len(texts)
		}
		vecs, err := e.embedBatch(ctx, texts[start:end])
		if err != nil {
			return nil, err
		}
		copy(out[start:end], vecs)
	}
	return out, nil
}

// embedBatch embeds one batch, retrying transient failures (сеть, 5xx) once.
func (e *Embedder) embedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(700 * time.Millisecond):
			}
		}
		vecs, err := e.tryBatch(ctx, texts)
		if err == nil {
			return vecs, nil
		}
		lastErr = err
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
	}
	return nil, lastErr
}

func (e *Embedder) tryBatch(ctx context.Context, texts []string) ([][]float32, error) {
	body, err := json.Marshal(embeddingRequest{Model: e.model, Input: texts})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.baseURL+"/embeddings", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if e.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+e.apiKey)
	}
	resp, err := e.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("embeddings запрос: %w", err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 256<<20))
	if err != nil {
		return nil, fmt.Errorf("embeddings ответ: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		var eb embeddingResponse
		_ = json.Unmarshal(raw, &eb)
		if eb.Error != nil && eb.Error.Message != "" {
			return nil, fmt.Errorf("embeddings %d: %s", resp.StatusCode, eb.Error.Message)
		}
		return nil, fmt.Errorf("embeddings: HTTP %d: %s", resp.StatusCode, clipText(string(raw), 200))
	}
	var parsed embeddingResponse
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, fmt.Errorf("embeddings: разбор ответа: %w", err)
	}
	if len(parsed.Data) != len(texts) {
		return nil, fmt.Errorf("embeddings: получено %d векторов на %d текстов", len(parsed.Data), len(texts))
	}
	// Сервер вправе вернуть вектора не по порядку — раскладываем по index.
	out := make([][]float32, len(texts))
	for _, d := range parsed.Data {
		if d.Index < 0 || d.Index >= len(out) {
			return nil, fmt.Errorf("embeddings: некорректный index %d", d.Index)
		}
		out[d.Index] = normalizeVector(d.Embedding)
	}
	for i, v := range out {
		if len(v) == 0 {
			return nil, fmt.Errorf("embeddings: вектор %d пуст", i)
		}
	}
	return out, nil
}

// normalizeVector scales v to unit length in place of the caller's slice copy.
func normalizeVector(v []float32) []float32 {
	if len(v) == 0 {
		return v
	}
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	n := math.Sqrt(sum)
	if n == 0 {
		return v
	}
	inv := float32(1 / n)
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = x * inv
	}
	return out
}

// clipText shortens s to max runes with an ellipsis marker.
func clipText(s string, max int) string {
	runes := []rune(strings.TrimSpace(s))
	if len(runes) <= max {
		return string(runes)
	}
	return string(runes[:max]) + "…"
}
