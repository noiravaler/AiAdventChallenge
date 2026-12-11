package server

import (
	"strings"
	"testing"

	"ai-chat-go/api"
)

// Окно истории по токенам: старые реплики выбрасываются с головы,
// системное сообщение и текущий вопрос сохраняются.
func TestHistoryWindow(t *testing.T) {
	msgs := []api.Message{
		api.SystemMessage("sys"),
		api.UserMessage(strings.Repeat("а", 8000)), // ~4000 токенов
		api.AssistantMessage(strings.Repeat("b", 8000)),
		api.UserMessage("вопрос"),
	}
	out, dropped, tokens := historyWindow(msgs, 3000)
	if dropped != 2 || tokens > 3000+4000 {
		t.Fatalf("dropped=%d tokens=%d", dropped, tokens)
	}
	if out[0].Role != "system" || out[0].Content != "sys" {
		t.Fatalf("системное сообщение потеряно: %+v", out[0])
	}
	if out[len(out)-1].Content != "вопрос" {
		t.Fatalf("текущий вопрос потерян: %+v", out)
	}
	// Без бюджета — без выбросов.
	out2, dropped2, _ := historyWindow(msgs, 0)
	if dropped2 != 0 || len(out2) != len(msgs) {
		t.Fatalf("histMaxTokens=0 должен отключать окно: dropped=%d", dropped2)
	}
	// Всё влезает — выбросов нет.
	out3, dropped3, _ := historyWindow(msgs, 100000)
	if dropped3 != 0 || len(out3) != len(msgs) {
		t.Fatalf("всё должно влезть: dropped=%d", dropped3)
	}
}
