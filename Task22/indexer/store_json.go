package indexer

import (
	"encoding/json"
	"os"
	"sync"
)

// jsonStore is the alternative IndexStore backend: один человекочитаемый
// файл (удобно для экспорта/переноса/отладки). Каждое сохранение переписывает
// файл целиком, поэтому для больших корпоров предпочтителен SQLite.
type jsonStore struct {
	mu   sync.Mutex
	path string
}

// jsonFile is the on-disk layout of the JSON index.
type jsonFile struct {
	Model     string            `json:"model"`
	Dim       int               `json:"dim"`
	UpdatedAt string            `json:"updated_at"`
	Meta      map[string]string `json:"meta,omitempty"` // служебные метки (duration, …)
	Chunks    []Record          `json:"chunks"`
}

func openJSON(path string) (*jsonStore, error) {
	return &jsonStore{path: path}, nil
}

func (s *jsonStore) Name() string { return "json" }

func (s *jsonStore) Close() error { return nil }

// load reads the index file; отсутствующий файл = пустой индекс.
func (s *jsonStore) load() (jsonFile, error) {
	var f jsonFile
	b, err := os.ReadFile(s.path)
	if os.IsNotExist(err) {
		return f, nil
	}
	if err != nil {
		return f, err
	}
	if err := json.Unmarshal(b, &f); err != nil {
		return f, err
	}
	return f, nil
}

// save atomically writes the index (через временный файл + rename).
func (s *jsonStore) save(f jsonFile) error {
	b, err := json.MarshalIndent(f, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}

func (s *jsonStore) SaveSource(info SourceInfo, records []Record) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load()
	if err != nil {
		return err
	}
	// Убираем прежние чанки источника, добавляем новые в конец.
	kept := f.Chunks[:0:0]
	for _, r := range f.Chunks {
		if r.Meta.Source != info.Source {
			kept = append(kept, r)
		}
	}
	f.Chunks = append(kept, records...)
	f.Model = info.Model
	f.Dim = info.Dim
	f.UpdatedAt = info.UpdatedAt
	return s.save(f)
}

func (s *jsonStore) DeleteSource(source string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load()
	if err != nil {
		return err
	}
	kept := f.Chunks[:0:0]
	for _, r := range f.Chunks {
		if r.Meta.Source != source {
			kept = append(kept, r)
		}
	}
	f.Chunks = kept
	return s.save(f)
}

func (s *jsonStore) All() ([]Record, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load()
	if err != nil {
		return nil, err
	}
	return f.Chunks, nil
}

// SetMeta сохраняет служебную метаданную (indexer.StoreMeta) в файле индекса.
func (s *jsonStore) SetMeta(key, value string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load()
	if err != nil {
		return err
	}
	if f.Meta == nil {
		f.Meta = map[string]string{}
	}
	f.Meta[key] = value
	return s.save(f)
}

func (s *jsonStore) Stats() (Stats, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load()
	if err != nil {
		return Stats{}, err
	}
	st := Stats{Store: s.Name(), Path: s.path, Model: f.Model, Dim: f.Dim, Updated: f.UpdatedAt}
	if d := f.Meta["duration"]; d != "" {
		st.Duration = d
	}
	seen := map[string]SourceInfo{}
	for _, r := range f.Chunks {
		st.Chunks++
		si, ok := seen[r.Meta.Source]
		if !ok {
			si = SourceInfo{
				Source:   r.Meta.Source,
				Title:    r.Meta.Title,
				Strategy: r.Meta.Strategy,
				Model:    f.Model,
				Dim:      f.Dim,
			}
		}
		si.Chunks++
		seen[r.Meta.Source] = si
	}
	for _, si := range seen {
		st.Sources++
		st.List = append(st.List, si)
	}
	if f.UpdatedAt != "" {
		for i := range st.List {
			st.List[i].UpdatedAt = f.UpdatedAt
		}
	}
	return st, nil
}
