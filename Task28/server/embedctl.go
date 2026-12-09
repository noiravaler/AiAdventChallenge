package server

// Тумблер «локальная модель эмбеддингов» в блоке «Модели эмбеддингов и
// реранкера» (по аналогии с тумблером чат-модели, server/ollamactl.go):
//
//   - ВКЛ  — модель запускается: при необходимости поднимается сервер
//     (injected starter, app/ollama.go → ensureOllama), затем веса
//     предзагружаются в память (пустой POST /api/embed с keep_alive) —
//     UI показывает «запускается…»;
//   - ВЫКЛ — модель выгружается из памяти (keep_alive=0). Процесс
//     ollama serve НЕ останавливается (в отличие от тумблера чат-модели):
//     тем же сервером пользуется основная чат-модель.
//
// Жизненный цикл вместе с приложением: server.Run при старте прогревает
// локальную модель (warmupEmbedModel — первый RAG-поиск не ждёт загрузку
// весов); при остановке приложение выгружает её best-effort
// (UnloadLocalEmbed), если ollama serve не было поднято приложением.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"strings"

	"ai-chat-go/config"
)

// embedStatus — состояние локальной модели эмбеддингов для фронтенда
// (блок «embed» ответа GET /api/embed-models).
type embedStatus struct {
	Local     bool   `json:"local"`     // endpoint эмбеддингов — локальная Ollama
	Reachable bool   `json:"reachable"` // сервер отвечает
	Loaded    bool   `json:"loaded"`    // модель уже в памяти (GET /api/ps)
	Model     string `json:"model"`
	Endpoint  string `json:"endpoint"` // OpenAI-совместимый base URL эмбеддингов
}

// embedOllamaRoot — корень native API Ollama для endpoint'а эмбеддингов:
// AI_EMBED_BASE_URL без суффикса "/v1", иначе — как у основного endpoint
// (AI_OLLAMA_URL или AI_BASE_URL без "/v1", server/bench.go).
func (s *Server) embedOllamaRoot() string {
	if s.cfg.EmbedBaseURL != "" {
		return strings.TrimSuffix(strings.TrimRight(s.cfg.EmbedBaseURL, "/"), "/v1")
	}
	return s.ollamaRootURL()
}

// embedModelStatus — синхронная проверка: поднят ли сервер эмбеддингов и
// в памяти ли модель. Reserved-модели живут на внешнем провайдере (Polza) —
// их состояние не отслеживается и тумблер для них недоступен.
func (s *Server) embedModelStatus() embedStatus {
	model := s.currentEmbedModel()
	st := embedStatus{Model: model, Endpoint: s.embedEndpoint()}
	if isReservedEmbed(model) {
		return st
	}
	root := s.embedOllamaRoot()
	if u, err := url.Parse(root); err == nil && u.Host != "" && isLoopbackHost(u.Hostname()) {
		st.Local = true
		st.Reachable, st.Loaded = ollamaLoadState(context.Background(), root, model)
	}
	return st
}

// mainEndpointLocal — обслуживает ли основной endpoint локальная Ollama
// (для стиля списка rerank-моделей: локальные — зелёные, внешние — синие).
func (s *Server) mainEndpointLocal() bool {
	u, err := url.Parse(s.cfg.BaseURL)
	return err == nil && u.Host != "" && isLoopbackHost(u.Hostname())
}

// embedModelStart — ВКЛ: сервер (если не отвечает) + модель в память.
// Уже загруженная модель делает тумблер идемпотентным.
func (s *Server) embedModelStart(ctx context.Context) error {
	st := s.embedModelStatus()
	if !st.Local {
		return fmt.Errorf("тумблер управляет только локальной моделью эмбеддингов (endpoint %s — не локальная Ollama)", st.Endpoint)
	}
	if st.Reachable && st.Loaded {
		return nil // уже работает
	}
	if !st.Reachable {
		// Сервер не отвечает — пробуем поднять через переданный app стартер.
		if s.ollamaStart == nil {
			return errors.New("локальный сервер эмбеддингов недоступен — проверьте, что Ollama запущен")
		}
		sctx, cancel := context.WithTimeout(ctx, ollamaStartCtxTimeout)
		err := s.ollamaStart(sctx)
		cancel()
		if err != nil {
			return fmt.Errorf("не удалось запустить ollama serve: %w", err)
		}
		if st2 := s.embedModelStatus(); !st2.Reachable {
			return errors.New("ollama serve запущен, но не отвечает — смотрите bin/ollama.log")
		}
	}
	// Предзагрузка весов: пустой input + keep_alive — штатный способ Ollama
	// «прогреть» модель; ответ приходит только после загрузки.
	model := s.currentEmbedModel()
	lctx, cancel := context.WithTimeout(ctx, ollamaLoadTimeout)
	defer cancel()
	if err := ollamaEmbedWarm(lctx, s.embedOllamaRoot(), model, ollamaKeepAlive); err != nil {
		return err
	}
	log.Printf("embed-model: %q загружена в память (тумблер ВКЛ)", model)
	return nil
}

// embedModelStop — ВЫКЛ: выгрузка весов из памяти. Сервер ollama serve
// остаётся работать: им пользуется и чат-модель. Ошибки выгрузки
// возвращаются вызывающему — фронтенд покажет их и вернёт тумблер.
func (s *Server) embedModelStop() error {
	st := s.embedModelStatus()
	if !st.Local || !st.Reachable || !st.Loaded {
		return nil // выгружать нечего
	}
	uctx, cancel := context.WithTimeout(context.Background(), ollamaUnloadTimeout)
	defer cancel()
	if err := ollamaEmbedWarm(uctx, s.embedOllamaRoot(), st.Model, 0); err != nil {
		return err
	}
	log.Printf("embed-model: %q выгружена из памяти (тумблер ВЫКЛ)", st.Model)
	return nil
}

// warmupEmbedModel — прогрев локальной модели эмбеддингов при старте
// приложения (горутина из server.Run): ollama serve уже поднят ensureOllama
// в main, остаётся предзагрузить веса, чтобы первый поиск по индексу не ждал
// загрузку модели. Ошибка не критична — первый запрос загрузит модель сам.
func (s *Server) warmupEmbedModel() {
	st := s.embedModelStatus()
	if !st.Local || (st.Reachable && st.Loaded) {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), ollamaStartCtxTimeout+ollamaLoadTimeout)
	defer cancel()
	if err := s.embedModelStart(ctx); err != nil {
		log.Printf("embed-model: прогрев при старте не удался: %v (модель загрузится по запросу)", err)
		return
	}
	log.Printf("embed-model: %q предзагружена в память (старт приложения)", st.Model)
}

// UnloadLocalEmbed — best-effort выгрузка локальной модели эмбеддингов при
// остановке приложения. Вызывается из app перед stopOllama: если ollama
// serve поднят приложением, его остановка и так снимет все модели; выгрузка
// нужна, когда сервер запущен внешне (brew services и т.п.) — чтобы не
// держать веса в памяти после выхода чата. Берётся модель из конфига:
// переключение модели в UI не переживает перезапуск приложения.
func UnloadLocalEmbed(cfg config.Config) {
	model := strings.TrimSpace(cfg.EmbedModel)
	if model == "" || isReservedEmbed(model) {
		return
	}
	base := cfg.EmbedBaseURL
	if base == "" {
		base = cfg.BaseURL
	}
	root := strings.TrimSuffix(strings.TrimRight(base, "/"), "/v1")
	u, err := url.Parse(root)
	if err != nil || u.Host == "" || !isLoopbackHost(u.Hostname()) {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), ollamaUnloadTimeout)
	defer cancel()
	if err := ollamaEmbedWarm(ctx, root, model, 0); err != nil {
		log.Printf("embed-model: выгрузка %q при остановке не удалась: %v", model, err)
		return
	}
	log.Printf("embed-model: %q выгружена из памяти (остановка приложения)", model)
}

// ollamaEmbedWarm — предзагрузка (keep_alive > 0) или выгрузка (keep_alive=0)
// модели эмбеддингов: пустой POST /api/embed в native API Ollama. Пустой
// input валиден: модель загружается в память и тут же отдаёт пустой ответ.
func ollamaEmbedWarm(ctx context.Context, root, model string, keepAlive any) error {
	body, err := json.Marshal(map[string]any{
		"model":      model,
		"input":      "",
		"keep_alive": keepAlive,
	})
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		strings.TrimRight(root, "/")+"/api/embed", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		var msg struct {
			Error string `json:"error"`
		}
		_ = json.NewDecoder(resp.Body).Decode(&msg)
		if msg.Error != "" {
			return errors.New(msg.Error)
		}
		return fmt.Errorf("ollama /api/embed: HTTP %d", resp.StatusCode)
	}
	return nil
}
