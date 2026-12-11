package server

// Тест блоба «Диалог (15)»: 10 явных связанных вопросов (без ожидаемых
// ответов — проверка не выполняется) и 5 неявных после них, опирающихся
// на предыдущие реплики; у неявных — ожидаемые ответы и ожидаемые чанки.

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"ai-chat-go/api"
	"ai-chat-go/config"
)

func TestDialogChain(t *testing.T) {
	client := api.New("http://unused", "", 5*time.Second)
	ts := httptest.NewServer(New(client, config.Config{}).Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/api/dialog")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /api/dialog: %d", resp.StatusCode)
	}
	var out struct {
		Steps []struct {
			Question string   `json:"question"`
			Implicit bool     `json:"implicit"`
			Expected string   `json:"expected"`
			Chunks   []string `json:"chunks"`
		} `json:"steps"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatalf("decode: %v", err)
	}

	if len(out.Steps) != 15 {
		t.Fatalf("шагов = %d, ждём 15 (10 явных + 5 неявных)", len(out.Steps))
	}
	explicit, implicit := 0, 0
	for i, st := range out.Steps {
		if st.Question == "" {
			t.Errorf("шаг %d: пустой вопрос", i+1)
			continue
		}
		if st.Implicit {
			implicit++
			// У неявных вопросов есть ожидаемый ответ — иначе проверка не
			// имеет смысла; без него проверка не выполняется.
			if st.Expected == "" {
				t.Errorf("неявный шаг %d (%q) без ожидаемого ответа", i+1, st.Question)
			}
			if len(st.Chunks) == 0 {
				t.Errorf("неявный шаг %d (%q) без ожидаемых чанков", i+1, st.Question)
			}
		} else {
			explicit++
			// Явные вопросы строят контекст диалога: ожидаемого ответа у
			// них нет, сверка не выполняется.
			if st.Expected != "" {
				t.Errorf("явный шаг %d (%q) с ожидаемым ответом — проверка не должна выполняться", i+1, st.Question)
			}
			if len(st.Chunks) != 0 {
				t.Errorf("явный шаг %d (%q) с ожидаемыми чанками", i+1, st.Question)
			}
		}
	}
	if explicit != 10 || implicit != 5 {
		t.Errorf("явных = %d, неявных = %d; ждём 10 и 5", explicit, implicit)
	}
	// Неявные идут строго после явных.
	for i, st := range out.Steps {
		if st.Implicit && i < 10 {
			t.Errorf("неявный вопрос на позиции %d — должен идти после 10 явных", i+1)
		}
	}

	// Явные вопросы диалога не должны дословно совпадать с контрольными
	// вопросами quiz-блоба: сверка quizAnswerFor срабатывает по точному
	// совпадению текста — для явных вопросов диалога проверка выполняться
	// не должна ни при каком источнике отправки.
	qresp, err := http.Get(ts.URL + "/api/quiz")
	if err != nil {
		t.Fatal(err)
	}
	defer qresp.Body.Close()
	var qout struct {
		Questions []struct {
			Question string `json:"question"`
		} `json:"questions"`
	}
	if err := json.NewDecoder(qresp.Body).Decode(&qout); err != nil {
		t.Fatalf("decode quiz: %v", err)
	}
	for _, st := range out.Steps {
		for _, q := range qout.Questions {
			if st.Question == q.Question {
				t.Errorf("вопрос диалога %q совпадает с вопросом quiz — для него запустится нежелательная проверка", st.Question)
			}
		}
	}
}
