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
			{"en-alba", "Alba", "en-GB", "female", "alba", 6244152, "4206b7194018c7e345e5cfd99f147caad36285df858ea153d0188c40d9f261e5"},
			{"en-charles", "Charles", "en-GB", "male", "charles", 6195000, "21806203b56a8ee954b66a33fcdea636c67cd54760f20f12f7586062d9455337"},
			{"en-mary", "Mary", "en-US", "female", "mary", 5949240, "f05824557190fe66e39837337d65c6c400aa54920bae316e1245eeb4cd447b8b"},
			{"en-michael", "Michael", "en-US", "male", "michael", 7128888, "188f29bf53aca645d77accd44455b494a28e17d94b1658fbaec80f679371ad13"},
			{"en-anna", "Anna", "en-GB", "female", "anna", 7620408, "4f1a928fc92ae04367324cc5d880745c1e6680bd56bf99e5d26a1e80c2cff421"},
			{"en-vera", "Vera", "en-GB", "female", "vera", 6686520, "6deb7eb7606810edbba1c9639376d6750a8f441e464e279c43341debf5c29765"},
			{"en-eponine", "Eponine", "en-GB", "female", "eponine", 6932280, "897d1d697e433f4ac1f0a8957fd2d69b073e316935c681fe488a7bf63a2b9a7b"},
			{"en-caro", "Caro", "en-GB", "female", "caro_davy", 5064504, "971a47f7e655e4e377915b2862f2b1242aa4f27659ed936c85387bc2dfe17595"},
			{"en-paul", "Paul", "en-GB", "male", "paul", 6833976, "02b77e48b791c7ece818d7f85b98459bc8dc035104e6327635053ffb56898050"},
			{"en-peter", "Peter", "en-GB", "male", "peter_yearsley", 3639088, "7410cc6531929ea0ea7daa3a3f083a78239701df31acc60583172585a9304c3e"},
			{"en-jane", "Jane", "en-US", "female", "jane", 7325496, "495ff63b1757ceb68a7a8e2d369b780e9d60dcd98a25ef784e246c65c9af4d90"},
			{"en-eve", "Eve", "en-US", "female", "eve", 6145848, "d31289743fdf306517925afb91e99c27b4d336c127013d2c4d1212791a41cf37"},
			{"en-george", "George", "en-US", "male", "george", 5900088, "fc5ff4439cbbb532b69d2762524b55844e03352102f13376f2fa00443bc04090"},
			{"en-bill", "Bill", "en-US", "male", "bill_boerst", 6539064, "063b245f60f682a2403e4c61d2e8754e0a2916d75b2cd515cc97355a9e7a10a8"},
		}},
	{Code: "nl", ModelID: "voice_nl", folder: "dutch",
		model: File{"pocket-nl.safetensors", repo + "1e08e6a23401048648a9fdcfde2f89348215c2a7/languages/dutch/model.safetensors",
			"59b5c3249ab05e8b5fcb0a296e9b0cb0c0a20da5e1fd28c04bb90b2175612aeb", 219029196},
		tokenizer: File{"pocket-nl-tokenizer.json", repo + "4e1e0a3e611c51c0b4ed8174fc10f32a54644303/languages/dutch/tokenizer.json",
			"e6f610b98c427641b4ab0e1024dca7843e3d6b620871a14b204932e42c5a1736", 245206},
		Voices: []Voice{
			{"nl-daan", "Daan", "nl-NL", "male", "daan", 3884848, "be6b053e504c8345a9832c1e3676f539304a2921c416b7140ec5ebb5f95016c4"},
			{"nl-alba", "Alba", "nl-NL", "female", "alba", 6244152, "97382de7d9265cd3cbeb54dab54dd8b3db8e24bc12bdc540ac971be10f5e161a"},
			{"nl-anna", "Anna", "nl-NL", "female", "anna", 7620408, "ed10d118e1f2518b035ba01e8c2ed587cd4e0463c391038a067414f85d530494"},
			{"nl-jane", "Jane", "nl-NL", "female", "jane", 7325496, "36816d4767fe69a67eeb4d9778c71eea272f34d99d63c2af8c47cf772339b5c1"},
			{"nl-charles", "Charles", "nl-NL", "male", "charles", 6195000, "d7dfd18871ba1606420ac794b4eabb9d9f8ac6eebe79c4e3445810a4aa7e4248"},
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
