// Package speech knows the voices: which there are, the files each language needs, how Pocket TTS is started for a
// language, and how a text is prepared for it. Pocket TTS is a small program of its own (one process per language) that
// answers on 127.0.0.1 and runs on the processor.
package speech

import (
	"bytes"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"text/template"
)

// Title is the model name apps see.
const Title = "Pocket TTS"

// Voice is one voice; it speaks one language.
type Voice struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Lang   string `json:"lang"` // BCP-47
	Gender string `json:"gender"`

	file   string // Kyutai's name for it
	size   int64
	sha256 string
}

// File is a file to download: Name on disk, and where it comes from.
type File struct {
	Name, URL, SHA256 string
	Size              int64
}

// Language is one Pocket TTS model and its voices; the first voice is the default.
type Language struct {
	Code    string // en, nl
	ModelID string // the model's ID in the model list and its component's name in the metrics
	Voices  []Voice

	folder           string
	model, tokenizer File
}

const (
	repo      = "https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/"
	voicesRev = "a3055dcb533cf2ec90458008a01e7cef550bae2a"
)

// Languages are the languages Compass reads aloud. Only voices that may be used for anything are here: Kyutai also has
// some from the Expresso and EARS recordings, which are for non-commercial use.
var Languages = []*Language{
	{Code: "en", ModelID: "voice", folder: "english",
		model: File{"pocket-en.safetensors", repo + "a7056f505a4a8ca72d8b5fb1440071d6f1a35739/languages/english/model.safetensors",
			"4c56cbd171c63e8a26ea61f5d48b8a0cd8f3c51f4652c0ab9a19bfcced8c931d", 219029196},
		tokenizer: File{"pocket-en-tokenizer.json", repo + "00eac05ed3d16bdc3f6b5d598874019c34a89214/languages/english/tokenizer.json",
			"f498428e1eafee50492f7be13dc9bfafcfc12e508cd0eb1b01c92ecd5d8c6687", 245020},
		Voices: []Voice{
			{"en-charles", "Charles", "en-GB", "male", "charles", 6195000, "21806203b56a8ee954b66a33fcdea636c67cd54760f20f12f7586062d9455337"},
			{"en-eponine", "Eponine", "en-GB", "female", "eponine", 6932280, "897d1d697e433f4ac1f0a8957fd2d69b073e316935c681fe488a7bf63a2b9a7b"},
			{"en-eve", "Eve", "en-US", "female", "eve", 6145848, "d31289743fdf306517925afb91e99c27b4d336c127013d2c4d1212791a41cf37"},
			{"en-george", "George", "en-US", "male", "george", 5900088, "fc5ff4439cbbb532b69d2762524b55844e03352102f13376f2fa00443bc04090"},
		}},
	{Code: "nl", ModelID: "voice_nl", folder: "dutch",
		model: File{"pocket-nl.safetensors", repo + "1e08e6a23401048648a9fdcfde2f89348215c2a7/languages/dutch/model.safetensors",
			"59b5c3249ab05e8b5fcb0a296e9b0cb0c0a20da5e1fd28c04bb90b2175612aeb", 219029196},
		tokenizer: File{"pocket-nl-tokenizer.json", repo + "4e1e0a3e611c51c0b4ed8174fc10f32a54644303/languages/dutch/tokenizer.json",
			"e6f610b98c427641b4ab0e1024dca7843e3d6b620871a14b204932e42c5a1736", 245206},
		Voices: []Voice{
			{"nl-alba", "Alba", "nl-NL", "female", "alba", 6244152, "97382de7d9265cd3cbeb54dab54dd8b3db8e24bc12bdc540ac971be10f5e161a"},
			{"nl-anna", "Anna", "nl-NL", "female", "anna", 7620408, "ed10d118e1f2518b035ba01e8c2ed587cd4e0463c391038a067414f85d530494"},
		}},
}

// Find returns a voice and its language.
func Find(id string) (Voice, *Language, bool) {
	for _, l := range Languages {
		for _, v := range l.Voices {
			if v.ID == id {
				return v, l, true
			}
		}
	}
	return Voice{}, nil, false
}

// ByCode returns a language by its code, nil when there is no voice for it.
func ByCode(code string) *Language {
	for _, l := range Languages {
		if l.Code == code {
			return l
		}
	}
	return nil
}

// Prepare writes a sentence the way the language's model reads it well.
func (l *Language) Prepare(text string) string {
	if l.Code == "nl" {
		return dutch(text)
	}
	return text
}

func (l *Language) voiceFile(v Voice) File {
	return File{"pocket-" + v.ID + ".safetensors", repo + voicesRev + "/languages/" + l.folder + "/embeddings/" + v.file + ".safetensors", v.sha256, v.size}
}

// Files are the language's files: its model and its voices.
func (l *Language) Files() []File {
	out := []File{l.model, l.tokenizer}
	for _, v := range l.Voices {
		out = append(out, l.voiceFile(v))
	}
	return out
}

//go:embed en.yaml nl.yaml
var configs embed.FS

// Setup writes what the language's process needs into dir and returns its arguments and environment. paths are the
// downloaded files by name. Pocket TTS looks a voice up by its web address and keeps it under a hash of that address in
// its home folder; links put there beforehand make it find the checked files and fetch nothing.
func (l *Language) Setup(dir string, paths map[string]string, port, threads int) (args, env []string, err error) {
	home := filepath.Join(dir, l.Code)
	cache := filepath.Join(home, ".cache", "pocket_tts")
	if err := os.RemoveAll(home); err != nil {
		return nil, nil, err
	}
	if err := os.MkdirAll(cache, 0o755); err != nil {
		return nil, nil, err
	}
	for _, v := range l.Voices {
		f := l.voiceFile(v)
		sum := sha256.Sum256([]byte(f.URL))
		if err := os.Symlink(paths[f.Name], filepath.Join(cache, hex.EncodeToString(sum[:])+".safetensors")); err != nil {
			return nil, nil, err
		}
	}
	t, err := template.ParseFS(configs, l.Code+".yaml")
	if err != nil {
		return nil, nil, err
	}
	var b bytes.Buffer
	if err := t.Execute(&b, map[string]string{"Weights": paths[l.model.Name], "Tokenizer": paths[l.tokenizer.Name]}); err != nil {
		return nil, nil, err
	}
	config := filepath.Join(home, "config.yaml")
	if err := os.WriteFile(config, b.Bytes(), 0o644); err != nil {
		return nil, nil, err
	}
	args = []string{"serve", "--host", "127.0.0.1", "--port", strconv.Itoa(port), "--config", config,
		"--default-voice", paths[l.voiceFile(l.Voices[0]).Name]}
	env = []string{"HOME=" + home, "HF_HOME=" + home, "HF_HUB_OFFLINE=1", fmt.Sprintf("RAYON_NUM_THREADS=%d", threads), "TOKIO_WORKER_THREADS=1"}
	return args, env, nil
}

// VoiceURL is how Pocket TTS is asked for a voice.
func (l *Language) VoiceURL(v Voice) string { return l.voiceFile(v).URL }

func itoa(n int) string { return strconv.Itoa(n) }
