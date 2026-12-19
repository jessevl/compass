<h1 align="center">Compass</h1>

<p align="center"><b>Local AI for the Yard suite. Nothing leaves your box.</b></p>

<p align="center">
  <a href="https://github.com/jessevl/compass/actions/workflows/check.yml"><img src="https://github.com/jessevl/compass/actions/workflows/check.yml/badge.svg" alt="Checks"></a>
  <a href="https://github.com/jessevl/compass/releases/latest"><img src="https://img.shields.io/github/v/release/jessevl/compass?color=C24F3B" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-6F6A64" alt="License: AGPL-3.0"></a>
  <a href="https://github.com/jessevl/yard"><img src="https://img.shields.io/badge/part%20of-Yard%20suite-E8705F" alt="Part of the Yard suite"></a>
</p>

Compass runs small, open models on your own server and answers the suite apps' questions: summarise this story, sum up this thread, what is in this photo, read this aloud. Apps show an AI feature only when Compass can do it, and every app works without it.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/how-dark.webp"><img src="docs/images/how.webp" alt="Drift, Harbour and Lighthouse send small, named jobs to Compass, which runs models for text, images, search, voice and faces on the same box"></picture>

<a href="https://github.com/jessevl/yard"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/yard-dark.webp"><img src="docs/images/yard.webp" alt="Part of the Yard suite. Yard installs Compass with one switch, connects it to the apps on a private network and keeps it up to date. Get Yard."></picture></a>

## What it does in each app

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/apps-dark.webp"><img src="docs/images/apps.webp" alt="Drift names files, suggests tasks, tidies text and finds photos and faces. Harbour sums up threads, suggests replies and keeps recipes. Lighthouse summarises, translates and reads aloud."></picture>

## Built to share a home server

| | |
| --- | --- |
| **One image** | One Go binary runs and watches every model. The models download on first start and are checked against pinned checksums. |
| **Fair queueing** | What you are waiting for goes first. Background work uses what is left, and results are cached. |
| **A token per app** | Each app has its own token, and Compass is never published on a public address. |
| **Predictable answers** | Every task returns a fixed shape, so apps can rely on what comes back. |

## Models

| Part | Model | Licence |
| --- | --- | --- |
| Text and reading images | Qwen3.5-4B | Apache-2.0 |
| Text search | multilingual-e5-small | MIT |
| Photo search | SigLIP2 base | Apache-2.0 |
| Voice (English) | Kokoro-82M | Apache-2.0 |
| Faces | YuNet and SFace | MIT, Apache-2.0 |

About 4.6 GB in all. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists every model and library in the image, with its licence.

## Install

### With Yard (recommended)

In [Yard](https://github.com/jessevl/yard), switch Compass on in Settings › Compass. Yard puts it on a private network with the apps that use it and gives each app its token.

### On its own, with Docker Compose

```yaml
services:
  compass:
    image: ghcr.io/jessevl/compass:latest
    restart: unless-stopped
    ports: ["127.0.0.1:8040:8040"]
    volumes: ["compass-data:/data"]
volumes:
  compass-data:
```

Make a token for each app with `docker compose exec compass compass token add <app>`, and give the app Compass's address and that token. [docs/running.md](docs/running.md) covers every setting, the metrics and the experimental NVIDIA image.

## Documentation

- [API](docs/api.md): the contract: tasks, embeddings, faces, voice and metrics
- [Running Compass](docs/running.md): tokens, GPU, settings, storage and health

## Contributing

A Go gateway in front of llama.cpp and ONNX Runtime. `make check` runs the tests and `make eval` runs every task on the test set. Read [CONTRIBUTING.md](CONTRIBUTING.md) to get started, or [AGENTS.md](AGENTS.md) if you work with a coding agent.

## License

[AGPL-3.0](LICENSE). Report security issues privately through GitHub's *Report a vulnerability* ([SECURITY.md](SECURITY.md)).
