package indexer

import (
	"bytes"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// textExts — расширения файлов, которые считаются текстовыми документами
// при обходе каталога. Отдельно указанный файл читается независимо от
// расширения (но бинарники отвергаются по NUL-байту). PDF обрабатывается
// особенно: текст извлекается из несжатых text-only файлов (см. pdf.go).
var textExts = map[string]bool{
	".md": true, ".markdown": true, ".txt": true,
	".go": true, ".json": true, ".yaml": true, ".yml": true, ".toml": true,
	".csv": true, ".html": true, ".htm": true, ".xml": true, ".sql": true,
	".pdf": true,
}

// skipDirs — каталоги, пропускаемые при обходе (служебные и внешние).
var skipDirs = map[string]bool{
	".git": true, "node_modules": true, "vendor": true,
	"bin": true, "dist": true, "testdata": true,
}

// LoadSource загружает источник индексации: один файл или каталог
// (рекурсивно, только текстовые файлы). Скрытые и служебные каталоги
// пропускаются; бинарные файлы (NUL-байт) молча пропускаются при обходе
// каталога и дают ошибку при явном указании.
func LoadSource(path string) ([]Source, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return nil, fmt.Errorf("не указан путь к источнику")
	}
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !st.IsDir() {
		content, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		if strings.EqualFold(filepath.Ext(path), ".pdf") {
			text := extPDFText(content)
			if text == "" {
				return nil, fmt.Errorf("%s: не удалось извлечь текст (сжатый или сканированный PDF не поддерживается)", path)
			}
			return []Source{{Path: path, Title: filepath.Base(path), Content: text}}, nil
		}
		if bytes.ContainsRune(content, 0) {
			return nil, fmt.Errorf("%s: похоже на бинарный файл, индексировать нельзя", path)
		}
		return []Source{{Path: path, Title: filepath.Base(path), Content: string(content)}}, nil
	}

	var out []Source
	err = filepath.WalkDir(path, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		name := d.Name()
		if d.IsDir() {
			if p != path && (skipDirs[name] || strings.HasPrefix(name, ".")) {
				return fs.SkipDir
			}
			return nil
		}
		if !textExts[strings.ToLower(filepath.Ext(name))] {
			return nil
		}
		content, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		if strings.EqualFold(filepath.Ext(name), ".pdf") {
			// PDF: извлекаем текст; сжатые/сканированные пропускаем молча.
			text := extPDFText(content)
			if text == "" {
				return nil
			}
			out = append(out, Source{Path: p, Title: name, Content: text})
			return nil
		}
		if bytes.ContainsRune(content, 0) {
			return nil // бинарник с подходящим расширением — пропускаем
		}
		out = append(out, Source{Path: p, Title: name, Content: string(content)})
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// DirHasTextFiles reports whether the directory contains at least one text
// file (правила обхода те же, что у LoadSource: служебные и скрытые каталоги
// пропускаются). Используется, чтобы сообщить про пустую папку docs до
// запуска эмбеддингов, а не падать в середине конвейера.
func DirHasTextFiles(dir string) bool {
	st, err := os.Stat(dir)
	if err != nil || !st.IsDir() {
		return false
	}
	found := false
	_ = filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if found {
			return fs.SkipAll
		}
		if d.IsDir() {
			if p != dir && (skipDirs[d.Name()] || strings.HasPrefix(d.Name(), ".")) {
				return fs.SkipDir
			}
			return nil
		}
		if textExts[strings.ToLower(filepath.Ext(d.Name()))] {
			found = true
			return fs.SkipAll
		}
		return nil
	})
	return found
}
