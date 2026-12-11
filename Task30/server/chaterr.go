package server

import (
	"context"
	"errors"
	"fmt"
	"strings"
)

// friendlyError превращает сырую ошибку API/транспорта в понятное сообщение
// для пользователя. Локальные модели (Ollama) отвечают характерными текстами:
// модель не выгружена в память, не хватает RAM, сервер не поднят. Вместо
// «висим молча» или голого "connection refused" чат показывает, что делать.
func friendlyError(err error, model string) string {
	if err == nil {
		return ""
	}
	if errors.Is(err, context.Canceled) {
		return "генерация остановлена (запрос отменён)"
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "время генерации истекло — попробуйте ещё раз"
	}
	msg := strings.ToLower(err.Error())
	switch {
	case strings.Contains(msg, "not found, try pulling"),
		strings.Contains(msg, "no such model"),
		strings.Contains(msg, "model not found"),
		strings.Contains(msg, "не найдена"):
		return fmt.Sprintf("модель %q не найдена — выполните в терминале: ollama pull %s", model, model)
	case strings.Contains(msg, "requires more system memory"),
		strings.Contains(msg, "out of memory"),
		strings.Contains(msg, "memory required"),
		strings.Contains(msg, "failed to load model"),
		strings.Contains(msg, "не хватило памяти"):
		return fmt.Sprintf("модели %q не хватило памяти: закройте лишние приложения или возьмите модель поменьше", model)
	case strings.Contains(msg, "connection refused"),
		strings.Contains(msg, "no such host"),
		strings.Contains(msg, "connect: "),
		strings.Contains(msg, "connectex"):
		return "локальный сервер модели недоступен — проверьте, что Ollama запущен"
	case strings.Contains(msg, "context canceled"):
		return "генерация остановлена (запрос отменён)"
	case strings.Contains(msg, "context deadline exceeded"):
		return "время генерации истекло — попробуйте ещё раз"
	}
	return err.Error()
}
