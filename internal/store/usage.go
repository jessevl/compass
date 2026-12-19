package store

import (
	"database/sql"
	"encoding/json"
	"fmt"

	"compass/internal/stats"
)

// Usage keeps the ten-minute usage slots (counts and timings per app and function, never any input) in
// /data/cache/usage.db, so the per-app usage and the 24 h and 7 d windows survive a restart. Disposable like the cache.
type Usage struct{ db *sql.DB }

// OpenUsage opens or creates the usage table in path.
func OpenUsage(path string) (*Usage, error) {
	db, err := open(path)
	if err != nil {
		return nil, err
	}
	if _, err := db.Exec(`CREATE TABLE IF NOT EXISTS slots (start INTEGER NOT NULL, app TEXT NOT NULL, fn TEXT NOT NULL,
		counts BLOB NOT NULL, PRIMARY KEY (start, app, fn)) WITHOUT ROWID`); err != nil {
		return nil, err
	}
	return &Usage{db: db}, nil
}

// SaveSlots implements stats.Saver.
func (u *Usage) SaveSlots(m map[stats.SlotKey]*stats.Counts) error {
	if len(m) == 0 {
		return nil
	}
	tx, err := u.db.Begin()
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	for k, c := range m {
		b, _ := json.Marshal(c)
		if _, err := tx.Exec(`INSERT OR REPLACE INTO slots (start, app, fn, counts) VALUES (?, ?, ?, ?)`, k.Start, k.App, k.Fn, b); err != nil {
			return fmt.Errorf("save usage: %w", err)
		}
	}
	return tx.Commit()
}

// LoadSlots implements stats.Saver.
func (u *Usage) LoadSlots(since int64) (map[stats.SlotKey]*stats.Counts, error) {
	rows, err := u.db.Query(`SELECT start, app, fn, counts FROM slots WHERE start >= ?`, since)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[stats.SlotKey]*stats.Counts{}
	for rows.Next() {
		var k stats.SlotKey
		var b []byte
		if err := rows.Scan(&k.Start, &k.App, &k.Fn, &b); err != nil {
			return nil, err
		}
		var c stats.Counts
		if json.Unmarshal(b, &c) == nil {
			out[k] = &c
		}
	}
	return out, rows.Err()
}

// PruneSlots implements stats.Saver.
func (u *Usage) PruneSlots(before int64) error {
	_, err := u.db.Exec(`DELETE FROM slots WHERE start < ?`, before)
	return err
}

// Close closes the database.
func (u *Usage) Close() error { return u.db.Close() }
