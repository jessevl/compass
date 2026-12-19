// Command taskrun runs text tasks on a file of cases straight against a llama-server (no gateway, no cache), for
// repeatable evaluations: the same Go prompts, grammars and checks the service runs, with each item's time, model
// calls and tokens.
//
//	go run ./tools/taskrun -llama http://127.0.0.1:18094 -cases cases.json -runs 2 -out out.jsonl [-only cover] [-label x]
//
// A case is {"id", "task", "input"}; each line written is the case id, run, output or error, and the counts.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"slices"
	"strings"
	"time"

	"compass/internal/llm"
	"compass/internal/tasks"
)

type tcase struct {
	ID    string          `json:"id"`
	Task  string          `json:"task"`
	Input json.RawMessage `json:"input"`
}

func main() {
	url := flag.String("llama", "http://127.0.0.1:18094", "llama-server URL")
	file := flag.String("cases", "", "cases JSON file")
	runs := flag.Int("runs", 1, "runs per case")
	out := flag.String("out", "", "JSONL output (appended)")
	only := flag.String("only", "", "comma-separated tasks or case ids to run")
	label := flag.String("label", "", "label written with each line")
	flag.Parse()
	b, err := os.ReadFile(*file)
	if err != nil {
		log.Fatal(err)
	}
	var cs []tcase
	if err := json.Unmarshal(b, &cs); err != nil {
		log.Fatal(err)
	}
	f, err := os.OpenFile(*out, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	keep := strings.Split(*only, ",")
	chat := &llm.Chat{URL: *url}
	for _, c := range cs {
		if *only != "" && !slices.Contains(keep, c.Task) && !slices.Contains(keep, c.ID) {
			continue
		}
		t, ok := tasks.Get(c.Task)
		if !ok {
			log.Printf("%s: no task %s", c.ID, c.Task)
			continue
		}
		for r := 0; r < *runs; r++ {
			var calls, ptok, ctok int
			env := &tasks.Env{Complete: func(ctx context.Context, rq llm.Request, d func(string)) (llm.Result, error) {
				res, err := chat.Complete(ctx, rq, d)
				calls++
				ptok += res.PromptTokens
				ctok += res.CompletionTokens
				return res, err
			}}
			t0 := time.Now()
			v, err := t.Run(context.Background(), env, c.Input)
			line := map[string]any{"id": c.ID, "task": c.Task, "version": t.Version, "run": r, "label": *label,
				"ms": time.Since(t0).Milliseconds(), "calls": calls, "prompt_tokens": ptok, "completion_tokens": ctok}
			if err != nil {
				line["error"] = err.Error()
			} else {
				line["output"] = v
			}
			j, _ := json.Marshal(line)
			fmt.Fprintln(f, string(j))
			fmt.Printf("%s r%d %.1fs calls=%d err=%v\n", c.ID, r, time.Since(t0).Seconds(), calls, err)
		}
	}
}
