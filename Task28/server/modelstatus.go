package server

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// Статус локальной модели для фронтенда: пока генерация не выдала первый
// токен, интерфейс опрашивает GET /api/model-status и различает «думаю…»
// от «модель загружается в память…» (холодный старт занимает секунды).
// Только loopback: состояние чужого endpoint не отслеживаем.

const ollamaStatusTimeout = 1500 * time.Millisecond

type modelStatus struct {
	Local     bool   `json:"local"`     // основной endpoint — локальная Ollama
	Reachable bool   `json:"reachable"` // сервер отвечает
	Loaded    bool   `json:"loaded"`    // модель уже в памяти (GET /api/ps)
	Model     string `json:"model"`
}

func (s *Server) handleModelStatus(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, s.modelStatus(s.currentModel()))
}

// modelProbablyLoading — быстрая проверка для сторожа: endpoint похож на
// локальную Ollama, отвечает, но модели в памяти нет (значит, она грузится
// или её только что выгрузили). Неустранимые ошибки (модель не существует)
// сюда не попадают: Ollama отвечает на такой запрос мгновенной ошибкой 404.
func (s *Server) modelProbablyLoading(model string) bool {
	st := s.modelStatus(model)
	return st.Local && st.Reachable && !st.Loaded
}

// modelStatus — синхронная проверка состояния модели; используется и
// фронтендом (пока ответ не начал приходить), и сторожем handleChat.
func (s *Server) modelStatus(model string) modelStatus {
	st := modelStatus{Model: model}
	root := s.ollamaRootURL()
	if u, err := url.Parse(root); err == nil && u.Host != "" && isLoopbackHost(u.Hostname()) {
		st.Local = true
		st.Reachable, st.Loaded = ollamaLoadState(context.Background(), root, model)
	}
	return st
}

// ollamaLoadState опрашивает native API Ollama (GET /api/ps): поднят ли
// сервер и числится ли модель среди загруженных. Ошибки не фатальны —
// unreachable означает, что фронтенд покажет нейтральный «думаю…».
func ollamaLoadState(ctx context.Context, root, model string) (reachable, loaded bool) {
	cctx, cancel := context.WithTimeout(ctx, ollamaStatusTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(cctx, http.MethodGet, strings.TrimRight(root, "/")+"/api/ps", nil)
	if err != nil {
		return false, false
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return false, false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return true, false
	}
	var out struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	// Тело не разобралось как JSON /api/ps — endpoint не похож на Ollama
	// (например, тестовый SSE-апстрим): считаем его недоступным, чтобы не
	// выдавать «загрузку модели» на постороннем сервере.
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return false, false
	}
	for _, m := range out.Models {
		if sameModelName(m.Name, model) {
			return true, true
		}
	}
	return true, false
}

// sameModelName сравнивает имена моделей без тега (":latest" и варианты).
func sameModelName(a, b string) bool {
	return baseModelName(a) == baseModelName(b)
}

func baseModelName(name string) string {
	if i := strings.Index(name, ":"); i >= 0 {
		return name[:i]
	}
	return name
}

// isLoopbackHost сообщает, указывает ли хост на этот же компьютер — как в
// app/ollama.go: только такой Ollama мониторится и автоматически стартует.
func isLoopbackHost(host string) bool {
	if host == "localhost" || host == "127.0.0.1" || host == "::1" {
		return true
	}
	if ip := net.ParseIP(host); ip != nil {
		return ip.IsLoopback()
	}
	return false
}
