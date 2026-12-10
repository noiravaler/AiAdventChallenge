package main

// Управление жизненным циклом локального Ollama: приложение само запускает
// `ollama serve` при старте (если порт ещё свободен) и останавливает при
// завершении — по обычному выходу и по сигналу. Идея та же, что у mcpboot
// для локальных MCP-серверов: одна команда запускает всю цепочку.
//
// Правило владения: приложение останавливает только тот процесс, который
// подняло само. Если Ollama уже работал до старта (запущен вручную или как
// сервис brew), он используется как есть и при выходе не трогается.
// Рекомендуемая настройка — `brew services stop ollama`, тогда жизненный
// цикл модели полностью повторяет жизненный цикл приложения.

import (
	"fmt"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"ai-chat-go/config"
	"ai-chat-go/server"
)

const (
	ollamaProbeTimeout = 2 * time.Second  // один опрос готовности
	ollamaStartTimeout = 20 * time.Second // сколько ждать подъёма serve
	ollamaStopGrace    = 8 * time.Second  // SIGTERM → SIGKILL
	ollamaLogFile      = "bin/ollama.log" // вывод дочернего процесса
)

var (
	ollamaMu   sync.Mutex
	ollamaProc *exec.Cmd // не nil, только если процесс поднят приложением
	ollamaLog  *os.File
)

// ensureOllama гарантирует доступность локального Ollama: корень native API
// берётся из AI_OLLAMA_URL, иначе — из AI_BASE_URL без суффикса "/v1". Если
// сервер не отвечает, запускается `ollama serve` и приложение ждёт готовности.
// Нелокальный endpoint (например, GPUStack) пропускается без действий.
func ensureOllama(baseURL string) error {
	root := ollamaRoot(baseURL)
	u, err := url.Parse(root)
	if err != nil || u.Host == "" {
		return fmt.Errorf("не разобрать адрес %q: %w", root, err)
	}
	if !isLoopbackHost(u.Hostname()) {
		log.Printf("ollama: %s — нелокальный endpoint, автозапуск не нужен", root)
		return nil
	}
	if ollamaUp(root) {
		log.Printf("ollama: уже запущен на %s — использую как есть", root)
		return nil
	}
	bin, err := exec.LookPath("ollama")
	if err != nil {
		return fmt.Errorf("бинарник ollama не найден в PATH (brew install ollama): %w", err)
	}

	logFile, err := openOllamaLog()
	if err != nil {
		log.Printf("ollama: лог недоступен (%v) — вывод процесса скрыт", err)
	}
	cmd := exec.Command(bin, "serve")
	cmd.Env = append(os.Environ(), "OLLAMA_HOST="+u.Host)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} // своя группа: остановка разом
	if logFile != nil {
		cmd.Stdout = logFile
		cmd.Stderr = logFile
	}
	if err := cmd.Start(); err != nil {
		if logFile != nil {
			logFile.Close()
		}
		return fmt.Errorf("запуск `ollama serve`: %w", err)
	}

	// Ждём готовности. Если процесс умер, не дождавшись порта (например,
	// порт занял другой экземпляр между проверкой и стартом) — считаем
	// Ollama чужим: он отвечает, но останавливать его приложение не будет.
	deadline := time.Now().Add(ollamaStartTimeout)
	for !ollamaUp(root) {
		if cmd.Process.Signal(syscall.Signal(0)) != nil {
			_ = cmd.Wait()
			if logFile != nil {
				logFile.Close()
			}
			if ollamaUp(root) {
				log.Printf("ollama: порт занят другим экземпляром — использую как есть")
				return nil
			}
			return fmt.Errorf("`ollama serve` завершился, не подняв %s (лог: %s)", root, ollamaLogFile)
		}
		if time.Now().After(deadline) {
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
			if logFile != nil {
				logFile.Close()
			}
			return fmt.Errorf("`ollama serve` не поднялся за %s (лог: %s)", ollamaStartTimeout, ollamaLogFile)
		}
		time.Sleep(300 * time.Millisecond)
	}

	ollamaMu.Lock()
	ollamaProc = cmd
	ollamaLog = logFile
	ollamaMu.Unlock()
	log.Printf("ollama: запущен `ollama serve` (pid %d, %s, лог: %s)", cmd.Process.Pid, root, ollamaLogFile)
	return nil
}

// stopOllama останавливает поднятый приложением `ollama serve`. Безопасно
// вызывать сколько угодно раз и в любой момент: если приложение процесс не
// поднимало, функция ничего не делает.
func stopOllama() {
	ollamaMu.Lock()
	cmd, logF := ollamaProc, ollamaLog
	ollamaProc, ollamaLog = nil, nil
	ollamaMu.Unlock()
	if cmd == nil || cmd.Process == nil {
		return
	}
	pid := cmd.Process.Pid
	_ = syscall.Kill(-pid, syscall.SIGTERM) // вся группа: serve может держать потомков
	done := make(chan struct{})
	go func() { _ = cmd.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(ollamaStopGrace):
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		<-done
	}
	if logF != nil {
		logF.Close()
	}
	log.Printf("ollama: сервер остановлен (pid %d)", pid)
}

// ollamaOwned сообщает, поднят ли текущий `ollama serve` приложением
// (иначе сервер запущен внешне и при выходе выгружаются только веса).
func ollamaOwned() bool {
	ollamaMu.Lock()
	defer ollamaMu.Unlock()
	return ollamaProc != nil
}

// shutdownLocalLLM — остановка локального LLM-стека при завершении
// приложения. Если ollama serve поднят приложением, его остановка и так
// выгружает все модели; если сервер запущен внешне — заранее выгружаем
// веса модели эмбеддингов (server.UnloadLocalEmbed, best-effort), чтобы
// не держать их в памяти после выхода чата.
func shutdownLocalLLM(cfg config.Config) {
	if !ollamaOwned() {
		server.UnloadLocalEmbed(cfg)
	}
	stopOllama()
}

// ollamaUp проверяет готовность native API: лёгкий GET /api/version.
func ollamaUp(root string) bool {
	client := &http.Client{Timeout: ollamaProbeTimeout}
	resp, err := client.Get(strings.TrimRight(root, "/") + "/api/version")
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

// ollamaRoot возвращает корень native API Ollama: из AI_OLLAMA_URL, иначе —
// из baseURL без суффикса "/v1" (http://localhost:11434/v1 → http://localhost:11434).
// Та же логика, что в серверном бенчмарке (server/bench.go).
func ollamaRoot(baseURL string) string {
	if v := strings.TrimSpace(os.Getenv("AI_OLLAMA_URL")); v != "" {
		return v
	}
	return strings.TrimSuffix(strings.TrimRight(baseURL, "/"), "/v1")
}

// isLoopbackHost сообщает, указывает ли хост на этот же компьютер — только
// такой Ollama приложение имеет право запускать и останавливать.
func isLoopbackHost(host string) bool {
	if host == "localhost" || host == "127.0.0.1" || host == "::1" {
		return true
	}
	if ip := net.ParseIP(host); ip != nil {
		return ip.IsLoopback()
	}
	return false
}

// openOllamaLog открывает файл лога дочернего процесса (append).
func openOllamaLog() (*os.File, error) {
	dir := filepath.Dir(ollamaLogFile)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	return os.OpenFile(ollamaLogFile, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
}
