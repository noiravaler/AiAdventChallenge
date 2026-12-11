// Команда router-bench (Task30): прогон контрольного набора из 20 запросов
// разной сложности через работающее приложение и сбор метрик роутера:
//   - сколько запросов обработано локально, сколько ушли в облако;
//   - сколько стоило бы отправить ВСЁ в облако (по токенам);
//   - сколько данных (символов промпта) не покинуло устройство;
//   - латентность, эскалации, результаты проверки локальных ответов.
//
// Приложение должно быть запущено (./bin/ai-chat -no-open), прокси — тоже
// (./bin/router-proxy proxy/.env) для авто-режима. Флаг -check-offline
// включает офлайн-тест: перед прогоном проверяется, что приложение в
// офлайн/локальном режиме (прокси остановлен), и каждый запрос обязан
// остаться локальным.
//
// Примеры:
//   go run ./cmd/router-bench -base http://127.0.0.1:5190
//   go run ./cmd/router-bench -check-offline
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

type query struct {
	ID    int    `json:"id"`
	Level string `json:"level"`
	Query string `json:"query"`
}

// routerLast — ответ GET /api/router/last (подмножество полей).
type routerLast struct {
	Empty            bool   `json:"empty"`
	Enabled          bool   `json:"enabled"`
	Mode             string `json:"mode"`
	Offline          bool   `json:"offline"`
	Target           string `json:"target"`
	Final            string `json:"final"`
	Reason           string `json:"reason"`
	Escalated        bool   `json:"escalated"`
	Validated        bool   `json:"validated"`
	Verdict          string `json:"verdict"`
	Model            string `json:"model"`
	PromptTokens     int    `json:"prompt_tokens"`
	CompletionTokens int    `json:"completion_tokens"`
	PromptChars      int    `json:"prompt_chars"`
	LatencyMS        int64  `json:"latency_ms"`
}

// routerStatus — ответ GET /api/router/status (подмножество полей).
type routerStatus struct {
	Enabled bool   `json:"enabled"`
	Mode    string `json:"mode"`
	Offline bool   `json:"offline"`
}

func main() {
	base := flag.String("base", "http://127.0.0.1:5190", "адрес приложения")
	queriesPath := flag.String("queries", "", "файл с запросами (по умолчанию — GET /api/router/queries, вопросы зашиты в приложение)")
	out := flag.String("out", "ROUTER_REPORT.md", "файл отчёта")
	priceIn := flag.Float64("price-in", 0.27, "цена облачных входных токенов, $ за 1M")
	priceOut := flag.Float64("price-out", 1.10, "цена облачных выходных токенов, $ за 1M")
	checkOffline := flag.Bool("check-offline", false, "офлайн-тест: требовать локальный режим и локальный финал каждого запроса")
	flag.Parse()

	var qs []query
	if *queriesPath == "" {
		// Вопросы берутся из приложения (GET /api/router/queries) — тот же
		// источник, что и у блоба «Проверка роутера» в UI.
		resp, err := http.Get(*base + "/api/router/queries") //nolint:noctx // утилита
		if err != nil {
			fatal("не удалось получить вопросы из %s: %v", *base, err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			fatal("GET /api/router/queries: HTTP %d", resp.StatusCode)
		}
		var payload struct {
			Queries []query `json:"queries"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
			fatal("не удалось разобрать ответ /api/router/queries: %v", err)
		}
		qs = payload.Queries
	} else {
		data, err := os.ReadFile(*queriesPath)
		if err != nil {
			fatal("не удалось прочитать %s: %v", *queriesPath, err)
		}
		if err := json.Unmarshal(data, &qs); err != nil {
			fatal("не удалось разобрать %s: %v", *queriesPath, err)
		}
	}
	if len(qs) == 0 {
		fatal("пустой набор запросов")
	}

	// Статус роутера перед прогоном (для -check-offline обязателен).
	status := fetchStatus(*base)
	if *checkOffline {
		if !status.Offline && status.Mode != "local_only" {
			fatal("офлайн-тест: приложение не в офлайн/локальном режиме (offline=%v, mode=%q) — остановите прокси и повторите", status.Offline, status.Mode)
		}
		fmt.Printf("офлайн-тест: режим подтверждён (offline=%v, mode=%q)\n", status.Offline, status.Mode)
	}

	type row struct {
		q        query
		last     routerLast
		answerOK bool
		err      string
	}
	rows := make([]row, 0, len(qs))

	for _, q := range qs {
		fmt.Printf("[%2d/%d] %s: %s… ", q.ID, len(qs), q.Level, short(q.Query, 40))
		// Чистый диалог перед каждым запросом: иначе история предыдущих
		// ответов раздувает контекст и искажает маршрутизацию и метрику
		// «сколько данных покинуло устройство».
		if err := postJSON(*base+"/api/reset", nil); err != nil {
			fatal("сброс истории: %v", err)
		}
		start := time.Now()
		answer, err := sendChat(*base, q.Query, *checkOffline)
		if err != nil {
			fmt.Printf("ОШИБКА: %v\n", err)
			rows = append(rows, row{q: q, err: err.Error()})
			continue
		}
		last := fetchLast(*base)
		elapsed := time.Since(start).Round(time.Millisecond)
		fmt.Printf("%s/%s (%s), %s, %d мс\n",
			last.Target, last.Final, last.Reason, verdictMark(last), elapsed.Milliseconds())
		rows = append(rows, row{q: q, last: last, answerOK: strings.TrimSpace(answer) != ""})
	}

	// --- Метрики ---
	var (
		localFinal, cloudFinal, escalated, validated, failed int
		totalPromptTok, totalCompletionTok                   int
		latencySumMS                                         int64
		byLevel                                              = map[string][2]int{} // level → {local, cloud}
	)
	// Приватность (символы, покинувшие/не покинувшие устройство). Для
	// облачных запросов сервер честно отдаёт prompt_chars (весь промпт:
	// система + вопрос + история). Для локальных запросов промпт считается
	// по вопросу + средней системной части (оценка S по облачным запросам):
	// система одна и та же для всех запросов.
	type rowChars struct {
		queryLen  int
		cloudLeft bool
		promptChars int
	}
	chars := make([]rowChars, len(rows))
	sysEstimate := 0
	cloudCount := 0
	for i, r := range rows {
		chars[i] = rowChars{queryLen: len(r.q.Query), cloudLeft: r.err == "" && r.last.Final == "cloud", promptChars: r.last.PromptChars}
		if chars[i].cloudLeft && r.last.PromptChars > 0 {
			sysEstimate += r.last.PromptChars - len(r.q.Query)
			cloudCount++
		}
	}
	if cloudCount > 0 {
		sysEstimate /= cloudCount
	}
	if sysEstimate < 0 {
		sysEstimate = 0
	}
	var charsLeft, charsTotal int
	for i, r := range rows {
		if r.err != "" {
			continue
		}
		total := sysEstimate + chars[i].queryLen
		charsTotal += total
		if !chars[i].cloudLeft {
			charsLeft += total
		} else {
			// Для облачных точнее серверная цифра (судья/инструменты).
			if chars[i].promptChars > 0 {
				charsTotal += chars[i].promptChars - total
				charsLeft += 0
			}
		}
	}
	for _, r := range rows {
		if r.err != "" {
			failed++
			continue
		}
		last := r.last
		if last.Final == "cloud" {
			cloudFinal++
			m := byLevel[r.q.Level]
			m[1]++
			byLevel[r.q.Level] = m
		} else {
			localFinal++
			m := byLevel[r.q.Level]
			m[0]++
			byLevel[r.q.Level] = m
		}
		if last.Escalated {
			escalated++
		}
		if last.Validated {
			validated++
		}
		totalPromptTok += last.PromptTokens
		totalCompletionTok += last.CompletionTokens
		latencySumMS += last.LatencyMS
	}
	answered := len(rows) - failed
	costAll := float64(totalPromptTok)/1e6**priceIn + float64(totalCompletionTok)/1e6**priceOut
	stayPct := 0.0
	if charsTotal > 0 {
		stayPct = 100 * float64(charsLeft) / float64(charsTotal)
	}

	var b strings.Builder
	b.WriteString("# Отчёт бенчмарка двухмодельного роутера (Task30)\n\n")
	fmt.Fprintf(&b, "Дата: %s\n\n", time.Now().Format("2006-01-02 15:04"))
	fmt.Fprintf(&b, "- Запросов: %d (отвечено: %d, ошибок: %d)\n", len(rows), answered, failed)
	fmt.Fprintf(&b, "- Обработано локально (финал): **%d**\n", localFinal)
	fmt.Fprintf(&b, "- Отправлено в облако (финал): **%d** (из них эскалаций после локальной попытки: %d)\n", cloudFinal, escalated)
	fmt.Fprintf(&b, "- Локальные ответы, прошедшие проверку судьёй: %d\n", validated)
	fmt.Fprintf(&b, "- Стоимость, если бы ВСЁ ушло в облако: **$%.4f** (%d промпт-токенов × $%.2f/M + %d выходных × $%.2f/M)\n",
		costAll, totalPromptTok, *priceIn, totalCompletionTok, *priceOut)
	fmt.Fprintf(&b, "- Данные не покинули устройство: **%d из %d символов промпта (%.1f%%)**\n\n", charsLeft, charsTotal, stayPct)

	if *checkOffline {
		b.WriteString("## Офлайн-тест\n\n")
		offlineOK := true
		for _, r := range rows {
			if r.err != "" || r.last.Final != "local" {
				offlineOK = false
			}
		}
		if offlineOK {
			fmt.Fprintf(&b, "✅ Все %d запросов обработаны локально при недоступном облаке; приложение работало.\n", len(rows))
		} else {
			fmt.Fprintf(&b, "❌ Часть запросов не осталась локальной — см. таблицу.\n")
		}
		b.WriteString("\n")
	}

	b.WriteString("## По уровням сложности\n\n")
	b.WriteString("| Уровень | Локально | Облако |\n|---|---|---|\n")
	for _, lvl := range []string{"простой", "средний", "сложный"} {
		m := byLevel[lvl]
		fmt.Fprintf(&b, "| %s | %d | %d |\n", lvl, m[0], m[1])
	}

	b.WriteString("\n## Детали по запросам\n\n")
	b.WriteString("| # | Уровень | Цель | Финал | Причина | Проверка | Модель | Токены (промпт/выход) | Латентность |\n")
	b.WriteString("|---|---|---|---|---|---|---|---|---|\n")
	for _, r := range rows {
		if r.err != "" {
			fmt.Fprintf(&b, "| %d | %s | — | — | ошибка: %s | — | — | — | — |\n", r.q.ID, r.q.Level, short(r.err, 60))
			continue
		}
		last := r.last
		check := "—"
		if last.Escalated {
			check = "эскалация"
		} else if last.Validated {
			check = "✓"
		}
		fmt.Fprintf(&b, "| %d | %s | %s | %s | %s | %s | %s | %d/%d | %d мс |\n",
			r.q.ID, r.q.Level, last.Target, last.Final, last.Reason, check, last.Model,
			last.PromptTokens, last.CompletionTokens, last.LatencyMS)
	}
	b.WriteString("\n> Метрика «не покинуло устройство»: символы промптов запросов с локальным финальным маршрутом (системная часть оценивается по облачным запросам).\n")

	if err := os.WriteFile(*out, []byte(b.String()), 0o644); err != nil {
		fatal("не удалось записать отчёт: %v", err)
	}
	fmt.Printf("\nОтчёт: %s\n", *out)
	fmt.Printf("Итого: локально %d, облако %d (эскалаций %d), «всё в облако» стоило бы $%.4f, на устройстве осталось %.1f%% символов\n",
		localFinal, cloudFinal, escalated, costAll, stayPct)
	if *checkOffline {
		ok := true
		for _, r := range rows {
			if r.err != "" || r.last.Final != "local" {
				ok = false
			}
		}
		if !ok {
			os.Exit(1)
		}
	}
}

func verdictMark(l routerLast) string {
	switch {
	case l.Escalated:
		return "эскалация"
	case l.Validated:
		return "проверено ✓"
	default:
		return ""
	}
}

func sendChat(base, message string, localOnly bool) (string, error) {
	body, _ := json.Marshal(map[string]any{
		"message":  message,
		"format":   "text",
		"maxTokens": 15000,
		"timeout":  30,
		"maxRounds": 6,
		"rag":      false,
	})
	req, err := http.NewRequest(http.MethodPost, strings.TrimRight(base, "/")+"/api/chat", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{Timeout: 10 * time.Minute}
	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	text, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("HTTP %d: %s", resp.StatusCode, short(string(text), 120))
	}
	return string(text), nil
}

func fetchStatus(base string) routerStatus {
	var st routerStatus
	if err := getJSON(base+"/api/router/status", &st); err != nil {
		fatal("приложение недоступно (%s): %v", base, err)
	}
	return st
}

func fetchLast(base string) routerLast {
	var last routerLast
	if err := getJSON(base+"/api/router/last", &last); err != nil {
		fatal("нет /api/router/last: %v", err)
	}
	return last
}

func getJSON(url string, out any) error {
	resp, err := http.Get(url) //nolint:gosec // адрес задаётся флагом
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP %d от %s", resp.StatusCode, url)
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

func postJSON(url string, payload any) error {
	var body io.Reader
	if payload != nil {
		b, err := json.Marshal(payload)
		if err != nil {
			return err
		}
		body = bytes.NewReader(b)
	}
	resp, err := http.Post(url, "application/json", body) //nolint:gosec // адрес задаётся флагом
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		return fmt.Errorf("HTTP %d от %s", resp.StatusCode, url)
	}
	return nil
}

func short(s string, n int) string {
	s = strings.TrimSpace(s)
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "router-bench: "+format+"\n", args...)
	os.Exit(1)
}
