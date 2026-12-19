package store

import (
	"path/filepath"
	"testing"

	"compass/internal/stats"
)

func TestTokens(t *testing.T) {
	ts, err := OpenTokens(filepath.Join(t.TempDir(), "c.db"))
	if err != nil {
		t.Fatal(err)
	}
	tok, err := ts.Add("drift", false)
	if err != nil {
		t.Fatal(err)
	}
	if app, admin, ok := ts.Check(tok); !ok || app != "drift" || admin {
		t.Fatalf("check: %s %v %v", app, admin, ok)
	}
	if _, _, ok := ts.Check(tok + "x"); ok {
		t.Fatal("a wrong token passed")
	}
	tok2, _ := ts.Add("drift", false)
	list, err := ts.List()
	if err != nil || len(list) != 1 {
		t.Fatalf("list: %v %v", list, err)
	}
	if want := hash(tok2)[:16]; list[0].Fingerprint != want {
		t.Fatalf("fingerprint %q, want %q (the current token's)", list[0].Fingerprint, want)
	}
	if _, _, ok := ts.Check(tok); ok {
		t.Fatal("the replaced token still works")
	}
	if ok, _ := ts.Revoke("drift"); !ok {
		t.Fatal("revoke")
	}
	if _, _, ok := ts.Check(tok2); ok {
		t.Fatal("a revoked token works")
	}
}

func TestCacheTrim(t *testing.T) {
	c, err := OpenCache(filepath.Join(t.TempDir(), "cache.db"), 1000)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 50; i++ {
		c.Put(Key("k", string(rune('a'+i))), "t", make([]byte, 100))
	}
	var total int64
	_ = c.db.QueryRow(`SELECT SUM(size) FROM results`).Scan(&total)
	if total > 1100 {
		t.Fatalf("cache holds %d bytes", total)
	}
	if _, ok := c.Get(Key("k", string(rune('a'+49)))); !ok {
		t.Fatal("the newest value was dropped")
	}
}

func TestUsageSlots(t *testing.T) {
	u, err := OpenUsage(filepath.Join(t.TempDir(), "usage.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer u.Close()
	c := &stats.Counts{Requests: 3, TokensOut: 40}
	c.Latency.Add(120)
	in := map[stats.SlotKey]*stats.Counts{{Start: 600, App: "drift", Fn: "speak"}: c, {Start: 1200, App: "drift", Fn: "faces"}: {Requests: 1}}
	if err := u.SaveSlots(in); err != nil {
		t.Fatal(err)
	}
	c.Requests = 4 // saved again: replaced, not added
	if err := u.SaveSlots(in); err != nil {
		t.Fatal(err)
	}
	if err := u.PruneSlots(1000); err != nil {
		t.Fatal(err)
	}
	got, err := u.LoadSlots(0)
	if err != nil || len(got) != 1 {
		t.Fatalf("load %v %v", got, err)
	}
	if all, _ := u.LoadSlots(0); all[stats.SlotKey{Start: 1200, App: "drift", Fn: "faces"}].Requests != 1 {
		t.Fatal("slot lost")
	}
	u.SaveSlots(map[stats.SlotKey]*stats.Counts{{Start: 1800, App: "x", Fn: "speak"}: c})
	got, _ = u.LoadSlots(1500)
	if g := got[stats.SlotKey{Start: 1800, App: "x", Fn: "speak"}]; g == nil || g.Requests != 4 || g.Latency.Count() != 1 {
		t.Fatalf("round trip %+v", g)
	}
}
