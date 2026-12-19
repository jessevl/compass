// Package store keeps Compass's two SQLite files: the tokens (/data/compass.db, kept) and the result cache
// (/data/cache/cache.db, disposable).
package store

import (
	"crypto/rand"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

func open(path string) (*sql.DB, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	db, err := sql.Open("sqlite", "file:"+path+"?_pragma=journal_mode(WAL)&_pragma=busy_timeout(5000)&_pragma=synchronous(NORMAL)")
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(4)
	return db, nil
}

// Tokens are the per-app bearer tokens, stored as SHA-256 hashes.
type Tokens struct{ db *sql.DB }

// Token is one app's token record (never the token itself).
type Token struct {
	App      string    `json:"app"`
	Admin    bool      `json:"admin"`
	Created  time.Time `json:"created"`
	LastUsed time.Time `json:"last_used,omitzero"`
	// Fingerprint is the first 16 hex characters of the token's SHA-256, so a manager (Yard) can tell whether the token
	// it holds is the current one without the token ever being shown.
	Fingerprint string `json:"fingerprint"`
}

// OpenTokens opens or creates the token table in path.
func OpenTokens(path string) (*Tokens, error) {
	db, err := open(path)
	if err != nil {
		return nil, err
	}
	if _, err := db.Exec(`CREATE TABLE IF NOT EXISTS tokens (app TEXT PRIMARY KEY, hash TEXT NOT NULL UNIQUE,
		admin INTEGER NOT NULL DEFAULT 0, created INTEGER NOT NULL, last_used INTEGER NOT NULL DEFAULT 0)`); err != nil {
		return nil, err
	}
	return &Tokens{db: db}, nil
}

func hash(tok string) string {
	h := sha256.Sum256([]byte(tok))
	return hex.EncodeToString(h[:])
}

var appRe = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]{0,31}$`)

// NormApp is the stored form of an app name: trimmed and lower-case, 1 to 32 of a-z, 0-9, '-' and '_'.
func NormApp(name string) (string, error) {
	n := strings.ToLower(strings.TrimSpace(name))
	if !appRe.MatchString(n) {
		return "", errors.New("an app name is 1 to 32 letters, digits, '-' or '_'")
	}
	return n, nil
}

// IsAdmin reports whether app holds an admin token.
func (t *Tokens) IsAdmin(app string) bool {
	var admin bool
	return t.db.QueryRow(`SELECT admin FROM tokens WHERE app = ?`, app).Scan(&admin) == nil && admin
}

// Add creates (or replaces) the token of an app and returns it; it is shown once and only its hash is kept.
func (t *Tokens) Add(app string, admin bool) (string, error) {
	app, err := NormApp(app)
	if err != nil {
		return "", err
	}
	b := make([]byte, 32)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	tok := "cmp_" + hex.EncodeToString(b)
	_, err = t.db.Exec(`INSERT INTO tokens (app, hash, admin, created) VALUES (?, ?, ?, ?)
		ON CONFLICT(app) DO UPDATE SET hash = excluded.hash, admin = excluded.admin, created = excluded.created, last_used = 0`,
		app, hash(tok), admin, time.Now().Unix())
	return tok, err
}

// Revoke deletes an app's token; ok is false when it had none.
func (t *Tokens) Revoke(app string) (bool, error) {
	app = strings.ToLower(strings.TrimSpace(app))
	r, err := t.db.Exec(`DELETE FROM tokens WHERE app = ?`, app)
	if err != nil {
		return false, err
	}
	n, _ := r.RowsAffected()
	return n > 0, nil
}

// List returns all apps with a token.
func (t *Tokens) List() ([]Token, error) {
	rows, err := t.db.Query(`SELECT app, admin, created, last_used, hash FROM tokens ORDER BY app`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Token
	for rows.Next() {
		var k Token
		var c, u int64
		var h string
		if err := rows.Scan(&k.App, &k.Admin, &c, &u, &h); err != nil {
			return nil, err
		}
		k.Created = time.Unix(c, 0).UTC()
		if len(h) >= 16 {
			k.Fingerprint = h[:16]
		}
		if u > 0 {
			k.LastUsed = time.Unix(u, 0).UTC()
		}
		out = append(out, k)
	}
	return out, rows.Err()
}

// Check returns the app a token belongs to; ok is false for an unknown token.
func (t *Tokens) Check(tok string) (app string, admin, ok bool) {
	if tok == "" {
		return "", false, false
	}
	h := hash(tok)
	if err := t.db.QueryRow(`SELECT app, admin FROM tokens WHERE hash = ?`, h).Scan(&app, &admin); err != nil {
		return "", false, false
	}
	// last_used at most once a minute per app keeps writes rare.
	_, _ = t.db.Exec(`UPDATE tokens SET last_used = ? WHERE hash = ? AND last_used < ?`, time.Now().Unix(), h, time.Now().Unix()-60)
	return app, admin, true
}

// Close closes the database.
func (t *Tokens) Close() error { return t.db.Close() }

// Cache holds task results by key, trimmed to a size cap by last use.
type Cache struct {
	db       *sql.DB
	maxBytes int64
}

// OpenCache opens or creates the cache in path, capped at maxBytes of stored values.
func OpenCache(path string, maxBytes int64) (*Cache, error) {
	db, err := open(path)
	if err != nil {
		return nil, err
	}
	if _, err := db.Exec(`CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY, kind TEXT NOT NULL, value BLOB NOT NULL,
		size INTEGER NOT NULL, created INTEGER NOT NULL, used INTEGER NOT NULL);
		CREATE INDEX IF NOT EXISTS results_used ON results(used)`); err != nil {
		return nil, err
	}
	return &Cache{db: db, maxBytes: maxBytes}, nil
}

// Key is the cache key of its parts.
func Key(parts ...string) string {
	h := sha256.New()
	for _, p := range parts {
		fmt.Fprintf(h, "%d:%s|", len(p), p)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// Get returns a stored value.
func (c *Cache) Get(key string) ([]byte, bool) {
	var v []byte
	if err := c.db.QueryRow(`SELECT value FROM results WHERE key = ?`, key).Scan(&v); err != nil {
		return nil, false
	}
	_, _ = c.db.Exec(`UPDATE results SET used = ? WHERE key = ?`, time.Now().Unix(), key)
	return v, true
}

// Put stores a value and trims the cache when it has grown past its cap.
func (c *Cache) Put(key, kind string, v []byte) {
	now := time.Now().Unix()
	_, _ = c.db.Exec(`INSERT OR REPLACE INTO results (key, kind, value, size, created, used) VALUES (?, ?, ?, ?, ?, ?)`,
		key, kind, v, len(v), now, now)
	var total int64
	if err := c.db.QueryRow(`SELECT COALESCE(SUM(size), 0) FROM results`).Scan(&total); err == nil && total > c.maxBytes {
		// Drop the least recently used quarter of the overflow's rows at a time.
		_, _ = c.db.Exec(`DELETE FROM results WHERE key IN (SELECT key FROM results ORDER BY used LIMIT
			(SELECT MAX(COUNT(*) / 4, 1) FROM results))`)
	}
}
