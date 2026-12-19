# Contributing

Thank you for helping. Read [AGENTS.md](AGENTS.md) first: it has the layout and the rules, for people and coding agents alike. Security problems go through [SECURITY.md](SECURITY.md), not a public issue. Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## What to work on

Pick an open issue, or open one to discuss a change first. A new task or a change to the API needs an app that uses it, so describe that use.

## Setup

You need Go (the version in `go.mod`; the toolchain downloads itself) and Docker for the image.

```sh
git clone https://github.com/jessevl/compass.git
cd compass
make check
```

`make check` needs no models. To try the real thing:

```sh
make dev-up              # builds the image and starts compass-dev on 127.0.0.1:18040
scripts/dev.sh token     # writes .dev/tokens.env with one token per app
make dev-logs
```

The first start downloads about 4.6 GB into `.dev/data`. If you already have the model files, set `COMPASS_DEV_MODELS` to their folder. App containers can join the Docker network `compass-dev` and call `http://compass-dev:8040`.

## Checking the quality of a task

- `make eval` runs the tasks on `testdata/fixtures.json` and saves outputs and timings in `.dev/eval/`. Read the outputs; each case says what to expect.
- The article tasks need a corpus, which is not in the repository because the articles are not ours to share. Set `COMPASS_BENCH_DIR` to your own (the format is at the top of `tools/eval.py`).
- `go run ./tools/taskrun` runs cases straight against a llama-server, to compare prompts.
- `tools/bench_misc.py <photo.jpg>` measures speech, embeddings and faces.

## Adding a text task

1. Describe it in [docs/api.md](docs/api.md): input, caps, output, errors.
2. Register it in `internal/tasks` with a version, a prompt, a grammar and a parser that refuses anything outside the documented shape.
3. Add unit tests for the caps and the parser, and cases to `testdata/fixtures.json`.

## Pull requests

- Keep one change per pull request and say what changed and why.
- Run `make check`, and `make image` when the `Dockerfile`, `worker/` or a lock changed. For a prompt change, show outputs before and after.
- Add a line to [CHANGELOG.md](CHANGELOG.md).

A maintainer releases a version by setting `VERSION` and pushing the tag `v<version>`.

By contributing you agree that your work is licensed under [AGPL-3.0-only](LICENSE).
