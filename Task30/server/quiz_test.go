package server

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
)

// Вердикт без поля correct — schema-нарушение: форматный ретрай, потом
// успешный вердикт (validateAnswer возвращает correct=true и счётчики).
func TestValidateAnswerRetryOnMissingField(t *testing.T) {
	var calls int32
	mux := http.NewServeMux()
	mux.HandleFunc("POST /chat/completions", func(w http.ResponseWriter, _ *http.Request) {
		if atomic.AddInt32(&calls, 1) == 1 {
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"{\"comment\": \"без correct\"}"}}]}`)
			return
		}
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"{\"correct\": false, \"comment\": \"не хватает фактов\"}"}}]}`)
	})
	up := httptest.NewServer(mux)
	defer up.Close()
	s := New(api.New(up.URL, "k", 5*time.Second), config.Config{BaseURL: up.URL, Model: "m", Timeout: 5 * time.Second})

	correct, comment, stats, err := s.validateAnswer(context.Background(), "ответ", "ожидание")
	if err != nil {
		t.Fatalf("не ждали ошибки: %v", err)
	}
	if correct || comment != "не хватает фактов" {
		t.Fatalf("вердикт: correct=%v comment=%q", correct, comment)
	}
	if stats.FormatRetries != 1 || stats.Calls != 2 {
		t.Fatalf("счётчики: %+v", stats)
	}
}
