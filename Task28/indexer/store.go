package indexer

import "fmt"

// SourceInfo describes one indexed source (строка реестра источников).
type SourceInfo struct {
	Source    string `json:"source"`
	Title     string `json:"title"`
	Chunks    int    `json:"chunks"`
	Strategy  string `json:"strategy"`
	Model     string `json:"model"`
	Dim       int    `json:"dim"`
	UpdatedAt string `json:"updated_at"`
}

// Stats is the index summary served by GET /api/index/status and printed by
// the CLI after building.
type Stats struct {
	Store    string       `json:"store"`                  // sqlite | json
	Path     string       `json:"path"`                   // файл хранилища
	Chunks   int          `json:"chunks"`                 // всего чанков
	Sources  int          `json:"sources"`                // всего источников
	Dim      int          `json:"dim"`                    // размерность векторов
	Model    string       `json:"model"`                  // модель эмбеддингов
	Updated  string       `json:"updated_at"`             // время последней записи
	Duration string       `json:"duration,omitempty"`     // время последней сборки (индексации)
	List     []SourceInfo `json:"sources_list,omitempty"` // реестр источников
}

// IndexStore is the storage backend of the index. Два варианта — SQLite
// (транзакции, дедуп, SQL-фильтры по метаданным) и JSON (читаемый экспорт);
// интерфейс одинаковый, так что позже можно добавить FAISS/HNSW, не трогая
// пайплайн и поиск.
type IndexStore interface {
	// SaveSource atomically replaces all chunks of one source: старые чанки
	// источника удаляются, новые вставляются, реестр обновляется.
	SaveSource(info SourceInfo, records []Record) error
	// DeleteSource removes the source and its chunks.
	DeleteSource(source string) error
	// All returns every record (brute-force поиск читает индекс целиком).
	All() ([]Record, error)
	// Stats returns the index summary.
	Stats() (Stats, error)
	// SetMeta сохраняет служебную метаданную в самом индексе (например
	// duration — время последней сборки); статус читает её без пересборки.
	SetMeta(key, value string) error
	// Name returns the backend kind ("sqlite" or "json").
	Name() string
	// Close releases the backend resources.
	Close() error
}

// OpenStore opens the index store by kind ("sqlite" or "json"; "" → sqlite).
func OpenStore(kind, path string) (IndexStore, error) {
	if path == "" {
		return nil, fmt.Errorf("не указан файл индекса (AI_INDEX_DB)")
	}
	switch kind {
	case "", "sqlite":
		return openSQLite(path)
	case "json":
		return openJSON(path)
	default:
		return nil, fmt.Errorf("неизвестное хранилище индекса: %q (доступны sqlite, json)", kind)
	}
}
