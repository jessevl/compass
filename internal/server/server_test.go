package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func testServer(t *testing.T) (*Server, http.Handler, string, string) {
	t.Helper()
	cfg := FromEnv()
	cfg.Data = t.TempDir()
	s, err := New(cfg, "test")
	if err != nil {
		t.Fatal(err)
	}
	app, _ := s.tokens.Add("drift", false)
	admin, _ := s.tokens.Add("admin", true)
	return s, s.Handler(), app, admin
}

func do(h http.Handler, method, path, token, body string) *httptest.ResponseRecorder {
	r := httptest.NewRequest(method, path, strings.NewReader(body))
	if token != "" {
		r.Header.Set("Authorization", "Bearer "+token)
	}
	r.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	return w
}

func errCode(w *httptest.ResponseRecorder) string {
	var e struct{ Error struct{ Code string } }
	_ = json.Unmarshal(w.Body.Bytes(), &e)
	return e.Error.Code
}

func TestAPIWhileLoading(t *testing.T) {
	_, h, app, _ := testServer(t)
	if w := do(h, "GET", "/v1/health", "", ""); w.Code != 200 || !strings.Contains(w.Body.String(), `"loading"`) {
		t.Fatalf("health %d %s", w.Code, w.Body)
	}
	if w := do(h, "GET", "/v1/capabilities", "", ""); w.Code != 401 || errCode(w) != "unauthorized" {
		t.Fatalf("no token: %d", w.Code)
	}
	w := do(h, "GET", "/v1/capabilities", app, "")
	var c struct {
		Tasks   []string
		Faces   bool
		Loading []any
		Models  map[string]string
	}
	if err := json.Unmarshal(w.Body.Bytes(), &c); err != nil || w.Code != 200 || len(c.Tasks) != 0 || c.Faces || len(c.Models) != 0 {
		t.Fatalf("capabilities %d %s", w.Code, w.Body)
	}
	if w := do(h, "POST", "/v1/text/nope", app, `{"input":{}}`); w.Code != 404 || errCode(w) != "unknown_task" {
		t.Fatalf("unknown task %d", w.Code)
	}
	if w := do(h, "POST", "/v1/text/summary", app, `{"input":{"title":"x","text":"y"}}`); w.Code != 503 || w.Header().Get("Retry-After") == "" {
		t.Fatalf("loading %d", w.Code)
	}
	if w := do(h, "POST", "/v1/faces", app, "x"); w.Code != 503 || errCode(w) != "loading" {
		t.Fatalf("faces %d", w.Code)
	}
	if w := do(h, "POST", "/v1/embed", app, `{"space":"text","texts":["a"]}`); w.Code != 503 {
		t.Fatalf("embed %d", w.Code)
	}
}

func TestAdminTokens(t *testing.T) {
	_, h, app, admin := testServer(t)
	if w := do(h, "GET", "/v1/tokens", app, ""); w.Code != 401 {
		t.Fatalf("app token listed tokens: %d", w.Code)
	}
	w := do(h, "POST", "/v1/tokens/harbour", admin, "")
	var tok struct{ Token string }
	_ = json.Unmarshal(w.Body.Bytes(), &tok)
	if w.Code != 200 || !strings.HasPrefix(tok.Token, "cmp_") {
		t.Fatalf("add %d %s", w.Code, w.Body)
	}
	if w := do(h, "GET", "/v1/capabilities", tok.Token, ""); w.Code != 200 {
		t.Fatalf("new token %d", w.Code)
	}
	if w := do(h, "DELETE", "/v1/tokens/harbour", admin, ""); w.Code != 200 {
		t.Fatalf("revoke %d", w.Code)
	}
	if w := do(h, "GET", "/v1/capabilities", tok.Token, ""); w.Code != 401 {
		t.Fatalf("revoked token %d", w.Code)
	}
	if w := do(h, "GET", "/v1/tokens", admin, ""); w.Code != 200 || strings.Contains(w.Body.String(), "cmp_") {
		t.Fatalf("list leaks tokens or fails: %d %s", w.Code, w.Body)
	}
}

func TestCanonical(t *testing.T) {
	a := canonical(json.RawMessage(`{"b": 1.50, "a": [1, {"y": 2, "x": 1}]}`))
	b := canonical(json.RawMessage(`{"a":[1,{"x":1,"y":2}],"b":1.50}`))
	if a != b {
		t.Fatalf("%s != %s", a, b)
	}
}
