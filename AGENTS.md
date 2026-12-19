# Rules for contributors and coding agents

These rules apply to people and to coding agents alike. [CONTRIBUTING.md](CONTRIBUTING.md) has the setup and the pull request steps.

## Project

Compass is a local AI service for a suite of self-hosted apps (Yard, Drift, Harbour, Lighthouse). Apps send it small, named jobs from their servers: summarize this article, embed these photos, read this text aloud. Compass runs the models on the same machine and answers. It has no user interface. License: AGPL-3.0-only.

[docs/api.md](docs/api.md) is the contract with the apps. When the code and the contract disagree, fix the code or agree on a change to the contract first.

## Layout

| Path | What is there |
| --- | --- |
| `cmd/compass/` | The command line: `serve`, `token`, `health`, `version` |
| `internal/server/` | HTTP API, start-up, configuration, metrics |
| `internal/tasks/` | Text tasks: prompts, grammars, parsing, one file per app |
| `internal/llm/` | The llama-server client |
| `internal/queue/` | Slots for waiting people (`now`) and background work (`later`) |
| `internal/store/` | Tokens, result cache, usage |
| `internal/models/` | Model list, downloads, checksums |
| `internal/audio/`, `internal/faces/` | Speech encoding; face detection and embedding in pure Go |
| `internal/stats/`, `internal/sysinfo/` | Counters and system readings |
| `worker/` | The Python worker for the ONNX models (picture search, voice) and its hashed locks |
| `tools/`, `testdata/` | Evaluation and timing tools; sample inputs |
| `scripts/` | Development instance; lock files |

## Commands

| Command | What it does |
| --- | --- |
| `make check` | Everything that must pass: `go vet`, the unused-code check and `go test ./...` |
| `make build` | The binary in `bin/compass` |
| `make image`, `make image-cuda` | The CPU or the NVIDIA image |
| `make dev-up`, `dev-down`, `dev-logs` | A development instance on `127.0.0.1:18040` |
| `make eval` | Runs the text tasks on sample inputs against the development instance |
| `scripts/lock-worker.sh` | Renews the Python locks after a change in `worker/requirements.txt` |

## Rules

- **Nothing leaves the machine.** Compass makes no outbound calls except the pinned model downloads.
- **Never log or store input.** Logs and metrics hold counts and timings only. The result cache is keyed by a hash and can be deleted at any time.
- **Tasks, not prompts.** An app never sends a prompt. Every task has input caps, constrained output and a documented shape.
- **Bump the task's `Version`** when its prompt, grammar or parsing changes. The version is part of the cache key.
- **A person waiting goes first.** Work marked `now` always finds a free slot, and background work gives way.
- **Optional for apps.** A failure is an error code from the contract, never a wrong answer in the documented shape.
- **Face results are stored by apps.** Keep models, thresholds and the embedding format as they are (see "Parity rule" in the contract).
- **Pinned inputs.** Models, base images and Python packages have fixed versions and checksums. Add the license of anything new to [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Code

- Go code passes `gofmt` and `go vet`. Wrap errors with context. `CGO_ENABLED=0` must keep working.
- Use bound parameters in SQL.
- New behavior has tests. Tests use fakes and need no model, network or GPU. Never skip, delete or weaken a test to make a change pass.

## Comments and docs

- Comments say why, in the present tense. Delete a comment that repeats the code.
- No decision numbers, dates or history in code or docs. History is in git.
- Examples use neutral names and domains such as `example.com`. Sample inputs are invented, never a real person's mail or files.
- Write plain English in short sentences. Change `docs/api.md` in the same change as the API.

## Commits

- Branch from `main`: `feat/...`, `fix/...`, `docs/...`.
- Use Conventional Commits with the area as scope: `fix(queue): ...`, `feat(tasks): ...`.
- Every commit passes `make check`. Do not commit secrets, models or `.dev/`.
