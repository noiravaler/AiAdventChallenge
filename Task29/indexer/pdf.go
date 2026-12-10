package indexer

import (
	"regexp"
	"strings"
)

// Минимальный экстрактор текста из простых (несжатых, text-only) PDF.
// Работает с файлами, где текст лежит в контентных потоках операторами
// "(... ) Tj" — именно такие PDF пишет генератор чек-листов. Сжатые
// (Flate) и векторные PDF не поддерживаются: extPDFText вернёт пустую
// строку, и LoadSource пропустит файл с пометкой в ошибке.

var (
	pdfStreamRe = regexp.MustCompile(`(?s)stream\r?\n(.*?)\r?\nendstream`)
	pdfTextOpRe = regexp.MustCompile(`\((?:\\.|[^\\()])*\)\s*Tj`)
	pdfStringRe = regexp.MustCompile(`^\(((?:\\.|[^\\()])*)\)\s*Tj$`)
)

// extPDFText извлекает текст PDF постранично. Каждая страница получает
// markdown-заголовок «## Страница N», чтобы structure-стратегия chunking
// складывала страницы в секции, а не вала весь текст в «часть N».
func extPDFText(raw []byte) string {
	var sb strings.Builder
	page := 0
	for _, m := range pdfStreamRe.FindAllSubmatch(raw, -1) {
		var pageText strings.Builder
		for _, op := range pdfTextOpRe.FindAllString(string(m[1]), -1) {
			if sm := pdfStringRe.FindStringSubmatch(strings.TrimSpace(op)); sm != nil {
				pageText.WriteString(unescapePDFString(sm[1]))
				pageText.WriteString("\n")
			}
		}
		text := strings.TrimSpace(pageText.String())
		if text == "" {
			continue
		}
		page++
		sb.WriteString("## Страница ")
		sb.WriteString(atoiText(page))
		sb.WriteString("\n\n")
		sb.WriteString(text)
		sb.WriteString("\n\n")
	}
	return strings.TrimSpace(sb.String())
}

// unescapePDFString раскрывает экранирование строк PDF: \n \r \t \b \f
// \( \) \\ и восьмеричные коды \ddd.
func unescapePDFString(s string) string {
	var sb strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c != '\\' || i+1 >= len(s) {
			sb.WriteByte(c)
			continue
		}
		i++
		switch s[i] {
		case 'n':
			sb.WriteByte('\n')
		case 'r':
			sb.WriteByte('\r')
		case 't':
			sb.WriteByte('\t')
		case 'b':
			sb.WriteByte('\b')
		case 'f':
			sb.WriteByte('\f')
		case '(', ')', '\\':
			sb.WriteByte(s[i])
		default:
			// восьмеричный код: до трёх цифр
			if s[i] >= '0' && s[i] <= '7' {
				val := 0
				digits := 0
				for i < len(s) && digits < 3 && s[i] >= '0' && s[i] <= '7' {
					val = val*8 + int(s[i]-'0')
					i++
					digits++
				}
				i--
				sb.WriteByte(byte(val))
			} else {
				sb.WriteByte(s[i])
			}
		}
	}
	return sb.String()
}

// atoiText — int в десятичную строку без strconv (маленький локальный хелпер).
func atoiText(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
