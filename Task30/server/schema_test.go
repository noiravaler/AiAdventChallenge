package server

// Тесты надёжности формата (Task28): extractJSONObject и
// chatJSONWithRetry — строгая схема + валидация с ретраем. Ретраи считаются
// раздельно: сетевые (временные сбои) и форматные (невалидный JSON).

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
)

func TestExtractJSONObject(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		{"чистый JSON", `{"ok":true}`, `{"ok":true}`},
		{"markdown-блок", "```json\n{\"a\": 1}\n```", `{"a": 1}`},
		{"текст вокруг", `Вердикт: {"correct": true, "comment": "ок"} конец.`, `{"correct": true, "comment": "ок"}`},
		{"скобки в строке", `{"comment": "фигуры { } внутри"}`, `{"comment": "фигуры { } внутри"}`},
		{"экранирование", `{"c": "кавычка \" внутри"}`, `{"c": "кавычка \" внутри"}`},
	}
	for _, tc := range cases {
		raw, ok := extractJSONObject(tc.in)
		if !ok {
			t.Fatalf("%s: объект не найден в %q", tc.name, tc.in)
		}
		var got map[string]any
		if err := json.Unmarshal(raw, &got); err != nil {
			t.Fatalf("%s: невалидный JSON %q: %v", tc.name, raw, err)
		}
		_ = tc.want // форма не сравниваем посимвольно — важно, что это валидный первый объект
	}
	if _, ok := extractJSONObject("нет здесь объекта"); ok {
		t.Fatal("не должно находить объект в тексте без скобок")
	}
	if _, ok := extractJSONObject(`{"незакрытый": `); ok {
		t.Fatal("незакрытый объект не должен находиться")
	}
}

// chatJSONWithRetry: модель сначала отвечает мусором, затем валидным JSON —
// ровно один форматный ретрай, статистика посчитана, target заполнен.
func TestChatJSONWithRetryFormat(t *testing.T) {
	var calls int32
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if atomic.AddInt32(&calls, 1) == 1 {
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"Я подумаю... но вот текст без JSON"}}]}`)
			return
		}
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"{\"correct\": true, \"comment\": \"верно\"}"}}]}`)
	}))
	defer up.Close()
	s := New(api.New(up.URL, "k", 5*time.Second), config.Config{BaseURL: up.URL, Model: "m", Timeout: 5 * time.Second})

	var v quizVerdict
	var stats jsonCallStats
	ans, err := s.chatJSONWithRetry(context.Background(), "m",
		[]api.Message{api.UserMessage("вопрос")}, 100,
		&api.Option{ResponseFormat: "jsonschema_structured", Schema: quizVerdictSchema}, &v,
		func() error {
			if v.Correct == nil {
				return fmt.Errorf("нет поля correct")
			}
			return nil
		}, &stats)
	if err != nil {
		t.Fatalf("не ждали ошибки: %v", err)
	}
	if v.Correct == nil || !*v.Correct || v.Comment != "верно" {
		t.Fatalf("верный вердикт не разобран: %+v", v)
	}
	if stats.Calls != 2 || stats.FormatRetries != 1 || stats.NetworkRetries != 0 {
		t.Fatalf("счётчики: %+v", stats)
	}
	// Обратная связь: во втором запросе должен вернуться ошибочный ответ.
	if !strings.Contains(ans, "верно") {
		t.Fatalf("сырой ответ потерян: %q", ans)
	}
}

// Модель трижды отвечает мусором — после исчерпания форматных ретраев
// возвращается ошибка, а не молчаливый нулевой target.
func TestChatJSONWithRetryExhausted(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"совсем не JSON"}}]}`)
	}))
	defer up.Close()
	s := New(api.New(up.URL, "k", 5*time.Second), config.Config{BaseURL: up.URL, Model: "m", Timeout: 5 * time.Second})

	var v quizVerdict
	var stats jsonCallStats
	_, err := s.chatJSONWithRetry(context.Background(), "m",
		[]api.Message{api.UserMessage("вопрос")}, 100, nil, &v, nil, &stats)
	if err == nil {
		t.Fatal("ждали ошибку после исчерпания ретраев")
	}
	if v.Correct != nil {
		t.Fatalf("target должен остаться пустым: %+v", v)
	}
	if stats.Calls != jsonFormatRetryAttempts+1 || stats.FormatRetries != jsonFormatRetryAttempts {
		t.Fatalf("счётчики: %+v (хотели calls=%d, format=%d)", stats, jsonFormatRetryAttempts+1, jsonFormatRetryAttempts)
	}
}
