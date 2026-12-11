// Команда router-proxy — локальный шлюз к облачному провайдеру (Task30).
//
// Ключ облачного API НЕ хранится в клиентском приложении: приложение ходит
// только на этот прокси, а прокси подставляет реальный ключ и пересылает
// запрос в облако. Ключ лежит в proxy/.env, который не коммитится
// (.gitignore покрывает .env*.env на любой глубине).
//
// Говорит по OpenAI-совместимому протоколу:
//   POST /v1/chat/completions — проксирование (стрим и не-стрим),
//   GET  /v1/models           — список моделей из белого списка,
//   GET  /health              — живость прокси (для offline-детектора клиента).
//
// Аутентификация клиента: заголовок X-Proxy-Token (или Bearer) должен
// совпадать с PROXY_TOKEN из proxy/.env.
//
// Дополнительно: ограничение частоты запросов на IP и журнал объёма данных.
package main

import (
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

type config struct {
	cloudAPIKey   string
	cloudBaseURL  string
	proxyToken    string
	allowedModels map[string]bool
	listenAddr    string
}

func loadConfig(path string) (config, error) {
	var cfg config
	data, err := os.ReadFile(path)
	if err != nil {
		return cfg, fmt.Errorf("нет файла конфигурации %s: %w", path, err)
	}
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		k = strings.TrimSpace(k)
		v = strings.TrimSpace(v)
		switch k {
		case "CLOUD_API_KEY":
			cfg.cloudAPIKey = v
		case "CLOUD_BASE_URL":
			cfg.cloudBaseURL = v
		case "PROXY_TOKEN":
			cfg.proxyToken = v
		case "PROXY_ALLOWED_MODELS":
			cfg.allowedModels = map[string]bool{}
			for _, m := range strings.Split(v, ",") {
				if m = strings.TrimSpace(m); m != "" {
					cfg.allowedModels[m] = true
				}
			}
		case "PROXY_ADDR":
			cfg.listenAddr = v
		}
	}
	if cfg.cloudBaseURL == "" {
		cfg.cloudBaseURL = "https://api.deepseek.com"
	}
	if cfg.listenAddr == "" {
		cfg.listenAddr = "127.0.0.1:5191"
	}
	if len(cfg.allowedModels) == 0 {
		cfg.allowedModels = map[string]bool{"deepseek-flash": true}
	}
	if cfg.cloudAPIKey == "" {
		return cfg, fmt.Errorf("CLOUD_API_KEY не задан в %s", path)
	}
	if cfg.proxyToken == "" {
		return cfg, fmt.Errorf("PROXY_TOKEN не задан в %s", path)
	}
	return cfg, nil
}

// limiter — простой ограничитель частоты на IP: не более max запросов за окно.
type limiter struct {
	mu    sync.Mutex
	window time.Duration
	max   int
	seen  map[string][]time.Time
}

func newLimiter(window time.Duration, max int) *limiter {
	return &limiter{window: window, max: max, seen: map[string][]time.Time{}}
}

func (l *limiter) allow(ip string) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := time.Now()
	keep := l.seen[ip][:0]
	for _, t := range l.seen[ip] {
		if now.Sub(t) < l.window {
			keep = append(keep, t)
		}
	}
	if len(keep) >= l.max {
		l.seen[ip] = keep
		return false
	}
	l.seen[ip] = append(keep, now)
	return true
}

type proxy struct {
	cfg     config
	client  *http.Client
	limiter *limiter
	mu      sync.Mutex
	bytesIn int64
	bytesOut int64
}

func main() {
	envPath := "proxy/.env"
	if n := len(os.Args); n > 1 {
		envPath = os.Args[1]
	}
	cfg, err := loadConfig(envPath)
	if err != nil {
		log.Fatalf("router-proxy: %v", err)
	}
	if _, err := url.Parse(cfg.cloudBaseURL); err != nil {
		log.Fatalf("router-proxy: неверный CLOUD_BASE_URL: %v", err)
	}
	p := &proxy{
		cfg:     cfg,
		client:  &http.Client{Timeout: 5 * time.Minute},
		limiter: newLimiter(time.Minute, 30),
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/health", p.handleHealth)
	// /v1/health — тот же пинг, но по пути относительно /v1: клиент
	// конфигурируется URL-ом с суффиксом /v1 (AI_CLOUD_PROXY_URL).
	mux.HandleFunc("/v1/health", p.handleHealth)
	mux.HandleFunc("/v1/models", p.auth(p.handleModels))
	mux.HandleFunc("/v1/chat/completions", p.auth(p.handleChat))

	srv := &http.Server{
		Addr:              cfg.listenAddr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}
	log.Printf("router-proxy: слушаю http://%s → %s (модели: %v)",
		cfg.listenAddr, cfg.cloudBaseURL, keysOf(cfg.allowedModels))
	if err := srv.ListenAndServe(); err != nil {
		log.Fatalf("router-proxy: %v", err)
	}
}

func keysOf(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

// auth проверяет токен клиента (X-Proxy-Token или Bearer).
func (p *proxy) auth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		token := r.Header.Get("X-Proxy-Token")
		if token == "" {
			if auth := r.Header.Get("Authorization"); strings.HasPrefix(auth, "Bearer ") {
				token = strings.TrimPrefix(auth, "Bearer ")
			}
		}
		if token != p.cfg.proxyToken {
			http.Error(w, `{"error":{"message":"нет доступа к прокси (неверный токен)"}}`, http.StatusUnauthorized)
			return
		}
		next(w, r)
	}
}

func (p *proxy) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	io.WriteString(w, `{"ok":true}`)
}

func (p *proxy) handleModels(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	var b strings.Builder
	b.WriteString(`{"object":"list","data":[`)
	first := true
	for m := range p.cfg.allowedModels {
		if !first {
			b.WriteString(",")
		}
		first = false
		b.WriteString(fmt.Sprintf(`{"id":%q,"object":"model"}`, m))
	}
	b.WriteString(`]}`)
	io.WriteString(w, b.String())
}

// handleChat проксирует запрос: проверяет модель по белому списку,
// подменяет авторизацию на облачный ключ, перенаправляет тело как есть.
func (p *proxy) handleChat(w http.ResponseWriter, r *http.Request) {
	ip := clientIP(r)
	if !p.limiter.allow(ip) {
		http.Error(w, `{"error":{"message":"слишком много запросов к прокси"}}`, http.StatusTooManyRequests)
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 32<<20))
	if err != nil {
		http.Error(w, `{"error":{"message":"не удалось прочитать тело запроса"}}`, http.StatusBadRequest)
		return
	}

	// Проверка модели по белому списку (грубая, по подстроке "model":"...").
	if m := extractModel(body); m != "" && !p.cfg.allowedModels[m] {
		log.Printf("router-proxy: отклонена модель %q не из белого списка (ip=%s)", m, ip)
		http.Error(w, fmt.Sprintf(`{"error":{"message":"модель %q недоступна через прокси"}}`, m), http.StatusForbidden)
		return
	}

	target, _ := url.Parse(p.cfg.cloudBaseURL)
	rp := &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(target)
			pr.Out.URL.Path = "/chat/completions"
			pr.Out.URL.RawPath = ""
			pr.Out.Host = target.Host
			pr.Out.Header.Set("Authorization", "Bearer "+p.cfg.cloudAPIKey)
			pr.Out.Header.Del("X-Proxy-Token")
		},
		Transport: p.client.Transport,
	}

	p.mu.Lock()
	p.bytesIn += int64(len(body))
	p.mu.Unlock()
	start := time.Now()

	rec := &captureWriter{ResponseWriter: w, code: http.StatusOK}
	rp.ServeHTTP(rec, p.rebuild(r, body))

	p.mu.Lock()
	p.bytesOut += int64(rec.written)
	p.mu.Unlock()
	log.Printf("router-proxy: %s %s → %d (in %d B, out %d B, %s, ip=%s)",
		ip, r.URL.Path, rec.code, len(body), rec.written, time.Since(start).Round(100*time.Millisecond), ip)
}

func (p *proxy) rebuild(r *http.Request, body []byte) *http.Request {
	out := r.Clone(r.Context())
	out.Body = io.NopCloser(strings.NewReader(string(body)))
	out.ContentLength = int64(len(body))
	out.Header.Set("Content-Length", strconv.Itoa(len(body)))
	return out
}

type captureWriter struct {
	http.ResponseWriter
	code    int
	written int64
}

func (c *captureWriter) WriteHeader(code int) {
	c.code = code
	c.ResponseWriter.WriteHeader(code)
}

func (c *captureWriter) Write(b []byte) (int, error) {
	n, err := c.ResponseWriter.Write(b)
	c.written += int64(n)
	return n, err
}

func (c *captureWriter) Flush() {
	if f, ok := c.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func clientIP(r *http.Request) string {
	host := r.RemoteAddr
	if i := strings.LastIndex(host, ":"); i > 0 {
		host = host[:i]
	}
	return host
}

func extractModel(body []byte) string {
	s := string(body)
	i := strings.Index(s, `"model"`)
	if i < 0 {
		return ""
	}
	rest := s[i+len(`"model"`):]
	rest = strings.TrimLeft(rest, " \t\r\n:")
	if !strings.HasPrefix(rest, `"`) {
		return ""
	}
	rest = rest[1:]
	j := strings.Index(rest, `"`)
	if j < 0 {
		return ""
	}
	return rest[:j]
}
