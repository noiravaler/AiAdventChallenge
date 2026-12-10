// Сценарии истории чата: сохранение текущего диалога в отдельный сценарий,
// список сценариев и запуск сценария — очистка текущей истории и подстановка
// сохранённой. Сценарии лежат в каталоге cfg.ScenarioDir (AI_SCENARIOS_DIR,
// по умолчанию «scenarios») по файлу на сценарий; системное сообщение в
// сценарий не попадает — при запуске система подставляется текущая из конфига.
package server

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"ai-chat-go/api"
)

// scenarioMessage — сообщение сценария (роль + текст; без системных).
type scenarioMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// scenarioFile — содержимое файла сценария.
type scenarioFile struct {
	Name     string            `json:"name"`     // имя, показываемое в меню
	Created  string            `json:"created"`  // RFC3339 момент сохранения
	Messages []scenarioMessage `json:"messages"` // реплики диалога по порядку
}

// scenarioSlug — безопасное имя файла: буквы/цифры/пробел/дефис/подчёркивание,
// остальное (включая разделители путей) — в подчёркивание.
var scenarioSlug = regexp.MustCompile(`[^\p{L}\p{N} _-]+`)

func scenarioFileName(name string) string {
	s := scenarioSlug.ReplaceAllString(strings.TrimSpace(name), "_")
	s = strings.TrimSpace(strings.ReplaceAll(s, " ", "_"))
	if s == "" {
		s = "scenario"
	}
	return s + ".json"
}

// handleScenarioList (GET /api/scenarios) — список сохранённых сценариев,
// новые сверху. Имя из файла (показываемое) берётся из содержимого.
func (s *Server) handleScenarioList(w http.ResponseWriter, _ *http.Request) {
	entries, err := os.ReadDir(s.scenarioDir)
	if err != nil {
		writeJSON(w, map[string]any{"scenarios": []any{}})
		return
	}
	type item struct {
		Name    string `json:"name"`
		Turns   int    `json:"turns"`
		Created string `json:"created"`
	}
	items := make([]item, 0, len(entries))
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(s.scenarioDir, e.Name()))
		if err != nil {
			continue
		}
		var sc scenarioFile
		if json.Unmarshal(raw, &sc) != nil || sc.Name == "" {
			continue
		}
		items = append(items, item{Name: sc.Name, Turns: len(sc.Messages), Created: sc.Created})
	}
	sort.Slice(items, func(i, j int) bool { return items[i].Created > items[j].Created })
	writeJSON(w, map[string]any{"scenarios": items})
}

// handleScenarioSave (POST /api/scenarios, {name}) — снимок текущей истории
// диалога (без системных сообщений) в отдельный сценарий. Пустое имя
// заменяется автоназванием с датой; пустая история — ошибка: сохранять
// нечего.
func (s *Server) handleScenarioSave(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Name string `json:"name"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	s.mu.Lock()
	msgs := make([]scenarioMessage, 0, len(s.hist))
	for _, m := range s.hist {
		if m.Role == "system" {
			continue
		}
		msgs = append(msgs, scenarioMessage{Role: m.Role, Content: m.Content})
	}
	s.mu.Unlock()
	if len(msgs) == 0 {
		http.Error(w, "история диалога пуста — сохранять нечего", http.StatusBadRequest)
		return
	}
	name := strings.TrimSpace(req.Name)
	if name == "" {
		name = "Сценарий " + time.Now().Format("02.01.2006 15:04")
	}
	sc := scenarioFile{
		Name:     name,
		Created:  time.Now().Format(time.RFC3339),
		Messages: msgs,
	}
	raw, err := json.MarshalIndent(sc, "", "  ")
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	if err := os.MkdirAll(s.scenarioDir, 0o755); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	// Сценарий с таким именем перезаписывается — сохранение идем новое.
	if err := os.WriteFile(filepath.Join(s.scenarioDir, scenarioFileName(name)), raw, 0o644); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	writeJSON(w, map[string]any{"ok": true, "name": name, "turns": len(msgs)})
}

// handleScenarioRun (POST /api/scenarios/run, {name}) — запуск сценария:
// текущая история диалога очищается и подставляется сохранённая (системное
// сообщение — текущее из конфига, реплики — по порядку). Ответ несёт
// сообщения, чтобы UI перерисовал диалог без повторного запроса.
func (s *Server) handleScenarioRun(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Name string `json:"name"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		http.Error(w, "invalid request body", http.StatusBadRequest)
		return
	}
	path := filepath.Join(s.scenarioDir, scenarioFileName(req.Name))
	raw, err := os.ReadFile(path)
	if err != nil {
		http.Error(w, fmt.Sprintf("сценарий %q не найден", req.Name), http.StatusNotFound)
		return
	}
	var sc scenarioFile
	if err := json.Unmarshal(raw, &sc); err != nil || len(sc.Messages) == 0 {
		http.Error(w, "файл сценария повреждён", http.StatusInternalServerError)
		return
	}
	s.mu.Lock()
	s.hist = make([]api.Message, 0, len(sc.Messages)+1)
	if s.cfg.System != "" {
		s.hist = append(s.hist, api.SystemMessage(s.cfg.System))
	}
	for _, m := range sc.Messages {
		s.hist = append(s.hist, api.Message{Role: m.Role, Content: m.Content})
	}
	s.mu.Unlock()
	writeJSON(w, map[string]any{"ok": true, "messages": sc.Messages})
}

// handleScenarioDelete (DELETE /api/scenarios?name=...) — удалить сценарий.
func (s *Server) handleScenarioDelete(w http.ResponseWriter, r *http.Request) {
	name := strings.TrimSpace(r.URL.Query().Get("name"))
	if name == "" {
		http.Error(w, "укажите имя сценария", http.StatusBadRequest)
		return
	}
	path := filepath.Join(s.scenarioDir, scenarioFileName(name))
	if err := os.Remove(path); err != nil {
		http.Error(w, fmt.Sprintf("сценарий %q не найден", name), http.StatusNotFound)
		return
	}
	writeJSON(w, map[string]bool{"ok": true})
}
