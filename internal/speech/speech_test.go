package speech

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestVoices(t *testing.T) {
	names, ids := map[string]bool{}, map[string]bool{}
	for _, l := range Languages {
		for _, v := range l.Voices {
			if ids[v.ID] || !strings.HasPrefix(v.ID, l.Code+"-") || !strings.HasPrefix(v.Lang, l.Code) || v.Gender == "" {
				t.Errorf("voice %+v", v)
			}
			ids[v.ID] = true
			if got, of, ok := Find(v.ID); !ok || got.Name != v.Name || of != l {
				t.Errorf("%s is not found", v.ID)
			}
			// Recordings for non-commercial use only.
			if v.file == "cosette" || v.file == "jean" {
				t.Errorf("%s may not be used", v.file)
			}
		}
		for _, f := range l.Files() {
			if names[f.Name] || len(f.SHA256) != 64 || f.Size == 0 || !strings.HasPrefix(f.URL, repo) {
				t.Errorf("file %+v", f)
			}
			names[f.Name] = true
		}
	}
	if ByCode("de") != nil || ByCode("nl") != Languages[1] {
		t.Error("ByCode")
	}
}

// The program finds every voice in its own cache, so it never downloads one.
func TestSetup(t *testing.T) {
	for _, l := range Languages {
		dir, paths := t.TempDir(), map[string]string{}
		for _, f := range l.Files() {
			paths[f.Name] = filepath.Join(dir, f.Name)
			if err := os.WriteFile(paths[f.Name], []byte(f.Name), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		for range 2 { // a second start finds the first one's links
			args, env, err := l.Setup(filepath.Join(dir, "run"), paths, 8044, 2)
			if err != nil {
				t.Fatal(err)
			}
			home := filepath.Join(dir, "run", l.Code)
			for _, v := range l.Voices {
				sum := sha256.Sum256([]byte(l.VoiceURL(v)))
				b, err := os.ReadFile(filepath.Join(home, ".cache", "pocket_tts", hex.EncodeToString(sum[:])+".safetensors"))
				if err != nil || string(b) != "pocket-"+v.ID+".safetensors" {
					t.Errorf("%s: %q %v", v.ID, b, err)
				}
			}
			c, err := os.ReadFile(filepath.Join(home, "config.yaml"))
			if err != nil || !strings.Contains(string(c), "weights_path: '"+paths["pocket-"+l.Code+".safetensors"]+"'") || strings.Contains(string(c), "hf://") {
				t.Errorf("config %v:\n%s", err, c)
			}
			if a := strings.Join(args, " "); !strings.Contains(a, "--host 127.0.0.1 --port 8044") || !strings.Contains(strings.Join(env, " "), "HOME="+home) {
				t.Errorf("%s %v", a, env)
			}
		}
	}
}
