package server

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
	"time"
)

// Тумблер «локальная модель» в блоке «Модели» сайдбара:
//
//   - ВКЛ  — модель запускается: при необходимости поднимается сервер
//     (injected starter, app/ollama.go → ensureOllama), затем веса
//     предзагружаются в память (пустой POST /api/generate с keep_alive) —
//     это занимает секунды, UI показывает «запускается…»;
//   - ВЫКЛ — модель останавливается: идущая генерация прерывается
//     (эмуляция падения модели в процессе ответа — стрим завершается
//     маркером «[ошибка: …]», а не зависает), затем останавливается сам
//     процесс ollama serve (app → stopOllama, только поднятый приложением);
//     если сервер запущен внешне и продолжает отвечать — модель хотя бы
//     выгружается из памяти (keep_alive=0) best-effort.

// errModelStopped — причина отмены генерации при выключении тумблера.
// handleChat читает её через context.Cause, чтобы показать честную причину
// («модель остановлена тумблером»), а не «запрос отменён».
var errModelStopped = errors.New("модель остановлена тумблером")

const (
	ollamaStartCtxTimeout = 30 * time.Second // ожидание подъёма сервера
	ollamaLoadTimeout     = 90 * time.Second // предзагрузка весов в память
	ollamaUnloadTimeout   = 10 * time.Second // выгрузка из памяти
	ollamaKeepAlive       = "30m"            // сколько модель живёт в памяти после ВКЛ
)

// handleLocalModel — POST /api/local-model {"enabled": true|false}.
// В ответ отдаёт актуальный modelStatus; при неудаче — 502 с понятным
// текстом (фронтенд показывает его красной строкой и возвращает тумблер).
func (s *Server) handleLocalModel(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Enabled bool `json:"enabled"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, `Некорректный запрос: нужно {"enabled": true|false}`, http.StatusBadRequest)
		return
	}
	model := s.currentModel()
	var err error
	if req.Enabled {
		err = s.localModelStart(r.Context(), model)
	} else {
		err = s.localModelStop(model)
	}
	if err != nil {
		log.Printf("local-model: переключение (%v) не удалось: %v", req.Enabled, err)
		http.Error(w, friendlyError(err, model), http.StatusBadGateway)
		return
	}
	writeJSON(w, s.modelStatus(model))
}

// localModelStart — ВКЛ: сервер (если не отвечает) + модель в память.
// Уже запущенная и загруженная модель делает тумблер идемпотентным.
func (s *Server) localModelStart(ctx context.Context, model string) error {
	st := s.modelStatus(model)
	if !st.Local {
		return fmt.Errorf("тумблер управляет только локальной моделью (endpoint %s — не локальная Ollama)", s.cfg.BaseURL)
	}
	if st.Reachable && st.Loaded {
		return nil // уже работает
	}
	if !st.Reachable {
		// Сервер не отвечает — пробуем поднять через переданный app стартер.
		if s.ollamaStart == nil {
			return errors.New("локальный сервер модели недоступен — проверьте, что Ollama запущен")
		}
		sctx, cancel := context.WithTimeout(ctx, ollamaStartCtxTimeout)
		err := s.ollamaStart(sctx)
		cancel()
		if err != nil {
			return fmt.Errorf("не удалось запустить ollama serve: %w", err)
		}
		if st2 := s.modelStatus(model); !st2.Reachable {
			return errors.New("ollama serve запущен, но не отвечает — смотрите bin/ollama.log")
		}
	}
	// Предзагрузка весов: пустой prompt + keep_alive — штатный способ
	// Ollama «прогреть» модель; ответ приходит только после загрузки.
	lctx, cancel := context.WithTimeout(ctx, ollamaLoadTimeout)
	defer cancel()
	if err := ollamaGenerate(lctx, s.ollamaRootURL(), map[string]any{
		"model":      model,
		"keep_alive": ollamaKeepAlive,
		"stream":     false,
	}); err != nil {
		return err
	}
	log.Printf("local-model: %q загружена в память (тумблер ВКЛ)", model)
	return nil
}

// localModelStop — ВЫКЛ: сначала останавливаем идущую генерацию (эмуляция
// падения модели в процессе ответа), затем останавливаем сам процесс
// ollama serve (если приложение им владеет — stopOllama). Если после этого
// сервер всё ещё отвечает (Ollama запущен внешне), выгружаем модель из
// памяти best-effort: полного контроля над чужим процессом нет.
func (s *Server) localModelStop(model string) error {
	s.stopCurrentGeneration()
	if s.ollamaStop != nil {
		s.ollamaStop()
	}
	st := s.modelStatus(model)
	if st.Local && st.Reachable && st.Loaded {
		uctx, cancel := context.WithTimeout(context.Background(), ollamaUnloadTimeout)
		err := ollamaGenerate(uctx, s.ollamaRootURL(), map[string]any{
			"model":      model,
			"keep_alive": 0,
			"stream":     false,
		})
		cancel()
		if err != nil {
			log.Printf("local-model: выгрузка %q не удалась: %v", model, err)
		} else {
			log.Printf("local-model: %q выгружена из памяти (сервер запущен внешне — тумблер не владеет процессом)", model)
		}
	}
	return nil
}

// stopCurrentGeneration отменяет текущую генерацию с причиной
// errModelStopped (если она идёт). Генерация одна (слот genCh),
// поэтому очистка слота не требует сравнения функций.
func (s *Server) stopCurrentGeneration() {
	s.curGenMu.Lock()
	cancel := s.curGenCancel
	s.curGenCancel = nil
	s.curGenMu.Unlock()
	if cancel != nil {
		log.Printf("local-model: останавливаю текущую генерацию (тумблер ВЫКЛ)")
		cancel(errModelStopped)
	}
}

// setCurrentGen вызывается из handleChat на время генерации.
func (s *Server) setCurrentGen(cancel context.CancelCauseFunc) {
	s.curGenMu.Lock()
	s.curGenCancel = cancel
	s.curGenMu.Unlock()
}

// clearCurrentGen снимает запомненный cancel (вызывается в defer handleChat
// до освобождения слота genCh — конфликтов с новой генерацией нет).
func (s *Server) clearCurrentGen() {
	s.curGenMu.Lock()
	s.curGenCancel = nil
	s.curGenMu.Unlock()
}

// ollamaRootIsLoopback сообщает, указывает ли корень native API на этот же
// компьютер — только такой сервер управляется тумблером.
func ollamaRootIsLoopback(root string) bool {
	u, err := url.Parse(root)
	if err != nil || u.Host == "" {
		return false
	}
	return isLoopbackHost(u.Hostname())
}

// ollamaRefused — быстрая проверка «сервер остановлен тумблером»: GET
// /api/version с коротким таймаутом. true — только при явном
// «connection refused»; таймауты и прочие ошибки трактуются в пользу
// запроса (медленный, но живой сервер не должен блокировать чат).
func ollamaRefused(root string) bool {
	ctx, cancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(root, "/")+"/api/version", nil)
	if err != nil {
		return false
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return strings.Contains(err.Error(), "connection refused")
	}
	resp.Body.Close()
	return false
}

// ollamaGenerate отправляет POST /api/generate в native API Ollama.
// Используется с пустым prompt: keep_alive > 0 — предзагрузка модели,
// keep_alive = 0 — выгрузка. Ошибка API возвращается как есть — тексты
// вида «...not found, try pulling» / «requires more system memory»
// переводятся в понятные сообщения friendlyError.
func ollamaGenerate(ctx context.Context, root string, payload map[string]any) error {
	body, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		strings.TrimRight(root, "/")+"/api/generate", bytes.NewReader(body))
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
		return fmt.Errorf("ollama /api/generate: HTTP %d", resp.StatusCode)
	}
	return nil
}
