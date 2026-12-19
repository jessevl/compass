// Package llm talks to the llama-server children: chat completions (streamed, grammar-constrained, thinking off)
// and text embeddings.
package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Request is one constrained completion.
type Request struct {
	System    string
	User      string
	Image     []byte // JPEG, sent with the user message
	Grammar   string
	MaxTokens int
	// Shots are worked examples sent before the user message as earlier turns: {user, assistant} pairs. They show a
	// small model the wanted language and register better than a description does.
	Shots [][2]string
	// Sampling; zero Temperature means the defaults below.
	Temperature     float64
	PresencePenalty float64
}

// Result is what the model wrote and how long it took.
type Result struct {
	Text             string
	PromptTokens     int
	CompletionTokens int
	FirstToken       time.Duration
}

// Chat is a client for a chat llama-server.
type Chat struct {
	URL    string
	Client *http.Client
}

type message struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

// Complete runs a completion; onDelta (when set) gets the text as it is written.
func (c *Chat) Complete(ctx context.Context, r Request, onDelta func(string)) (Result, error) {
	var user any = r.User
	if len(r.Image) > 0 {
		user = []map[string]any{
			{"type": "image_url", "image_url": map[string]string{"url": "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(r.Image)}},
			{"type": "text", "text": r.User},
		}
	}
	temp, pp := r.Temperature, r.PresencePenalty
	if temp == 0 {
		temp, pp = 0.7, 1.5 // Qwen's recommended non-thinking sampling
	}
	body := map[string]any{
		"model":      "local",
		"messages":   messages(r.System, r.Shots, user),
		"max_tokens": r.MaxTokens, "temperature": temp, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
		"presence_penalty": pp, "chat_template_kwargs": map[string]any{"enable_thinking": false},
		"stream": true, "stream_options": map[string]any{"include_usage": true},
		"cache_prompt": false,
	}
	if r.Grammar != "" {
		body["grammar"] = r.Grammar
	}
	b, _ := json.Marshal(body)
	req, err := http.NewRequestWithContext(ctx, "POST", c.URL+"/v1/chat/completions", bytes.NewReader(b))
	if err != nil {
		return Result{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	client := c.Client
	if client == nil {
		client = http.DefaultClient
	}
	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return Result{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 2000))
		return Result{}, fmt.Errorf("llama-server %d: %s", resp.StatusCode, strings.TrimSpace(string(msg)))
	}
	var out Result
	var sb strings.Builder
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			break
		}
		var ev struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				PromptTokens     int `json:"prompt_tokens"`
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			continue
		}
		if ev.Error != nil {
			return out, errors.New("llama-server: " + ev.Error.Message)
		}
		if ev.Usage != nil {
			out.PromptTokens, out.CompletionTokens = ev.Usage.PromptTokens, ev.Usage.CompletionTokens
		}
		for _, ch := range ev.Choices {
			if ch.Delta.Content == "" {
				continue
			}
			if out.FirstToken == 0 {
				out.FirstToken = time.Since(start)
			}
			sb.WriteString(ch.Delta.Content)
			if onDelta != nil {
				onDelta(ch.Delta.Content)
			}
		}
	}
	if err := sc.Err(); err != nil {
		return out, err
	}
	out.Text = sb.String()
	return out, nil
}

func messages(system string, shots [][2]string, user any) []message {
	m := []message{{"system", system}}
	for _, s := range shots {
		m = append(m, message{"user", s[0]}, message{"assistant", s[1]})
	}
	return append(m, message{"user", user})
}

// Embedder is a client for the embedding llama-server.
type Embedder struct {
	URL    string
	Client *http.Client
}

// MaxTokens is the longest input the text embedding model reads.
const MaxTokens = 510

// Embed returns one vector per input (normalised by the server).
func (e *Embedder) Embed(ctx context.Context, inputs []string) ([][]float32, error) {
	cut := make([]string, len(inputs))
	for i, s := range inputs {
		t, err := e.truncate(ctx, s)
		if err != nil {
			return nil, err
		}
		cut[i] = t
	}
	var resp struct {
		Data []struct {
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
	}
	if err := e.post(ctx, "/v1/embeddings", map[string]any{"input": cut, "model": "local"}, &resp); err != nil {
		return nil, err
	}
	out := make([][]float32, len(inputs))
	for _, d := range resp.Data {
		if d.Index >= 0 && d.Index < len(out) {
			out[d.Index] = d.Embedding
		}
	}
	for i, v := range out {
		if v == nil {
			return nil, fmt.Errorf("no vector for input %d", i)
		}
	}
	return out, nil
}

// truncate cuts a text to the model's input length (only long texts are tokenized to check).
func (e *Embedder) truncate(ctx context.Context, s string) (string, error) {
	if len(s) < 1000 {
		return s, nil
	}
	var tok struct {
		Tokens []int `json:"tokens"`
	}
	if err := e.post(ctx, "/tokenize", map[string]any{"content": s, "add_special": false}, &tok); err != nil {
		return "", err
	}
	if len(tok.Tokens) <= MaxTokens {
		return s, nil
	}
	var det struct {
		Content string `json:"content"`
	}
	if err := e.post(ctx, "/detokenize", map[string]any{"tokens": tok.Tokens[:MaxTokens]}, &det); err != nil {
		return "", err
	}
	return det.Content, nil
}

func (e *Embedder) post(ctx context.Context, path string, body any, out any) error {
	b, _ := json.Marshal(body)
	req, err := http.NewRequestWithContext(ctx, "POST", e.URL+path, bytes.NewReader(b))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	client := e.Client
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 2000))
		return fmt.Errorf("llama-server %s %d: %s", path, resp.StatusCode, strings.TrimSpace(string(msg)))
	}
	return json.NewDecoder(resp.Body).Decode(out)
}
