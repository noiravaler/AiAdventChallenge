package indexer

import (
	"database/sql"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	// Pure-Go SQLite (no cgo): индекс не тянет C-тулчейн, как и планировщик.
	_ "modernc.org/sqlite"
)

// sqliteSchema — таблицы индекса: chunks (текст + вектор BLOB + метаданные),
// sources (реестр источников) и index_meta (сводка: модель, размерность).
const sqliteSchema = `
CREATE TABLE IF NOT EXISTS chunks (
	chunk_id TEXT PRIMARY KEY,
	source   TEXT NOT NULL,
	title    TEXT NOT NULL DEFAULT '',
	section  TEXT NOT NULL DEFAULT '',
	ord      INTEGER NOT NULL DEFAULT 0,
	strategy TEXT NOT NULL DEFAULT '',
	text     TEXT NOT NULL,
	dim      INTEGER NOT NULL DEFAULT 0,
	vec      BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
CREATE TABLE IF NOT EXISTS sources (
	source     TEXT PRIMARY KEY,
	title      TEXT NOT NULL DEFAULT '',
	chunks     INTEGER NOT NULL DEFAULT 0,
	strategy   TEXT NOT NULL DEFAULT '',
	model      TEXT NOT NULL DEFAULT '',
	dim        INTEGER NOT NULL DEFAULT 0,
	updated_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS index_meta (
	key   TEXT PRIMARY KEY,
	value TEXT NOT NULL DEFAULT ''
);
`

// sqliteStore is the primary IndexStore backend.
type sqliteStore struct {
	db   *sql.DB
	path string
}

// openSQLite opens (creating if needed) the index database and its schema.
func openSQLite(path string) (*sqliteStore, error) {
	if dir := filepath.Dir(path); dir != "." && dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, err
		}
	}
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, err
	}
	// Один writer в SQLite: короткий busy_timeout сглаживает конкуренцию,
	// WAL ускоряет чтение во время записи.
	for _, pragma := range []string{
		"PRAGMA busy_timeout = 5000",
		"PRAGMA journal_mode = WAL",
	} {
		if _, err := db.Exec(pragma); err != nil {
			db.Close()
			return nil, fmt.Errorf("sqlite %s: %w", pragma, err)
		}
	}
	if _, err := db.Exec(sqliteSchema); err != nil {
		db.Close()
		return nil, fmt.Errorf("sqlite schema: %w", err)
	}
	return &sqliteStore{db: db, path: path}, nil
}

func (s *sqliteStore) Name() string { return "sqlite" }

func (s *sqliteStore) Close() error { return s.db.Close() }

// SaveSource заменяет все чанки источника одной транзакцией: повторная
// индексация обновляет источник, не создавая дубликатов (chunk_id стабильны).
func (s *sqliteStore) SaveSource(info SourceInfo, records []Record) error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback() // no-op после Commit

	if _, err := tx.Exec(`DELETE FROM chunks WHERE source = ?`, info.Source); err != nil {
		return err
	}
	if _, err := tx.Exec(`DELETE FROM sources WHERE source = ?`, info.Source); err != nil {
		return err
	}
	for _, r := range records {
		if _, err := tx.Exec(`INSERT INTO chunks
			(chunk_id, source, title, section, ord, strategy, text, dim, vec)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			r.ID, info.Source, r.Meta.Title, r.Meta.Section, r.Meta.Ord, r.Meta.Strategy,
			r.Text, len(r.Vector), encodeVector(r.Vector)); err != nil {
			return err
		}
	}
	if _, err := tx.Exec(`INSERT INTO sources
		(source, title, chunks, strategy, model, dim, updated_at)
		VALUES (?, ?, ?, ?, ?, ?, ?)`,
		info.Source, info.Title, len(records), info.Strategy, info.Model, info.Dim, info.UpdatedAt); err != nil {
		return err
	}
	// Сводка индекса (модель/размерность/время) — для Stats и проверки
	// совместимости при поиске.
	for key, value := range map[string]string{
		"model":      info.Model,
		"dim":        strconv.Itoa(info.Dim),
		"updated_at": info.UpdatedAt,
	} {
		if value == "" {
			continue
		}
		if _, err := tx.Exec(`INSERT INTO index_meta (key, value) VALUES (?, ?)
			ON CONFLICT(key) DO UPDATE SET value = excluded.value`, key, value); err != nil {
			return err
		}
	}
	return tx.Commit()
}

func (s *sqliteStore) DeleteSource(source string) error {
	if _, err := s.db.Exec(`DELETE FROM chunks WHERE source = ?`, source); err != nil {
		return err
	}
	_, err := s.db.Exec(`DELETE FROM sources WHERE source = ?`, source)
	return err
}

// All читает весь индекс для brute-force поиска (ORDER BY гарантирует
// стабильный порядок результатов при равных score).
func (s *sqliteStore) All() ([]Record, error) {
	rows, err := s.db.Query(`SELECT chunk_id, source, title, section, ord, strategy, text, vec
		FROM chunks ORDER BY source, ord`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var out []Record
	for rows.Next() {
		var r Record
		var vec []byte
		if err := rows.Scan(&r.ID, &r.Meta.Source, &r.Meta.Title, &r.Meta.Section,
			&r.Meta.Ord, &r.Meta.Strategy, &r.Text, &vec); err != nil {
			return nil, err
		}
		r.Vector = decodeVector(vec)
		if len(r.Vector) == 0 {
			return nil, fmt.Errorf("chunk %s: повреждённый вектор", r.ID)
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

func (s *sqliteStore) Stats() (Stats, error) {
	st := Stats{Store: s.Name(), Path: s.path}
	if err := s.db.QueryRow(`SELECT COUNT(*) FROM chunks`).Scan(&st.Chunks); err != nil {
		return st, err
	}
	if err := s.db.QueryRow(`SELECT COUNT(*) FROM sources`).Scan(&st.Sources); err != nil {
		return st, err
	}
	_ = s.db.QueryRow(`SELECT value FROM index_meta WHERE key = 'model'`).Scan(&st.Model)
	var dim string
	_ = s.db.QueryRow(`SELECT value FROM index_meta WHERE key = 'dim'`).Scan(&dim)
	st.Dim = atoiDefault(dim, 0)
	_ = s.db.QueryRow(`SELECT value FROM index_meta WHERE key = 'updated_at'`).Scan(&st.Updated)
	_ = s.db.QueryRow(`SELECT value FROM index_meta WHERE key = 'duration'`).Scan(&st.Duration)
	rows, err := s.db.Query(`SELECT source, title, chunks, strategy, model, dim, updated_at
		FROM sources ORDER BY source`)
	if err != nil {
		return st, err
	}
	defer rows.Close()
	for rows.Next() {
		var si SourceInfo
		if err := rows.Scan(&si.Source, &si.Title, &si.Chunks, &si.Strategy, &si.Model, &si.Dim, &si.UpdatedAt); err != nil {
			return st, err
		}
		st.List = append(st.List, si)
	}
	return st, rows.Err()
}

// SetMeta сохраняет пару key/value в index_meta (upsert).
func (s *sqliteStore) SetMeta(key, value string) error {
	_, err := s.db.Exec(`INSERT INTO index_meta (key, value) VALUES (?, ?)
		ON CONFLICT(key) DO UPDATE SET value = excluded.value`, key, value)
	return err
}

// encodeVector packs a float32 vector into a little-endian BLOB
// (4096 измерений × 4 байта = 16 КБ на чанк).
func encodeVector(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(x))
	}
	return b
}

// decodeVector unpacks a BLOB back into a float32 vector.
func decodeVector(b []byte) []float32 {
	if len(b)%4 != 0 {
		return nil
	}
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return v
}

// nowStamp — метка времени для реестра источников (RFC3339, локальное время).
func nowStamp() string {
	return time.Now().Format(time.RFC3339)
}

// atoiDefault parses s as int, returning def on any error.
func atoiDefault(s string, def int) int {
	n, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil {
		return def
	}
	return n
}
