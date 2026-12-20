# Running Compass

The [README](../README.md#install) has the compose file for a processor-only server.

## NVIDIA GPU

With an NVIDIA GPU (build target `cuda`; needs the NVIDIA container toolkit):

```yaml
services:
  compass:
    image: ghcr.io/jessevl/compass:0.5.0-cuda
    restart: unless-stopped
    ports: ["127.0.0.1:8040:8040"]
    volumes: ["compass-data:/data"]
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, count: 1, capabilities: [gpu]}]
volumes:
  compass-data:
```

The default settings use about 5.2 GB of graphics memory, so a 6 GB card is enough if nothing else runs on it. On a card
with 8 GB or more, `COMPASS_SLOTS: "4"` with `COMPASS_CONTEXT: "32768"` lets more background work run at once. Those two
do not fit on 6 GB.

The host's NVIDIA driver must support CUDA 13 (version 580 or newer). If the card does not start, Compass says so in its
log and in `device_note` of `GET /v1/capabilities`, and runs on the processor. Three parts always run on the processor: the
voices, face detection, and the words of a picture search (about 0.1 s each).

**Power at rest.** Switch the driver's persistence mode on, also after a restart of the host (`nvidia-persistenced` does
that; Ubuntu's unit for it starts with `--no-persistence-mode`, so it needs a drop-in). Without it the driver closes the
card when nothing uses it, and a closed card draws more: on an RTX A2000 27 W, against 7.5 W with Compass loaded and idle.
Yard's graphics card setup takes care of this.

## Tokens

Under Yard there is nothing to do: Yard gives every app its token, and Compass sits on a private network with the apps
that use it, never published.

Without Yard, create a token per app and give it to the app as `<APP>_COMPASS_URL` and `<APP>_COMPASS_TOKEN`:

```sh
docker compose exec compass compass token add lighthouse   # prints the token once
docker compose exec compass compass token list
docker compose exec compass compass token revoke lighthouse
docker compose exec compass compass token add admin --admin   # may manage tokens over the API (/v1/tokens)
```

## First start and storage

First start downloads about 4.9 GB of models. `GET /v1/capabilities` shows
progress under `loading`, and each feature appears as soon as its model is ready (faces and embeddings in seconds, text last).

The image runs as user `compass` (uid and gid 10001) and needs `/data` writable by it. A new named volume gets that
from the image. A volume (or bind mount) whose files belong to root needs one `chown` first:

```sh
docker compose run --rm --user 0 --entrypoint chown compass -R 10001:10001 /data
```

A bind mount can instead keep its owner when the container runs as that user (`user: "1000:1000"` in compose, with
`HOME=/tmp`).

## Metrics and health

`GET /v1/metrics` (admin token) shows what Compass uses and does: CPU time and memory per process (gateway, chat,
embeddings, worker, voices), the card when there is one (`nvidia-smi`), per function, app and priority the requests, latency
percentiles, first output, tokens and compute time, the queues, each model's state and download, and the disk. Apps read
their own usage with `GET /v1/usage`. Counts and timings only, never input ([api.md](api.md)).

`GET /v1/health` answers `ready: false` until every model is loaded; `compass health --ready` exits non-zero until
then (for a compose `depends_on: condition: service_healthy` that should wait for all models). On stop, Compass waits
up to 7 s for requests in flight.

## Configuration

| Variable | Default | |
|---|---|---|
| `COMPASS_ADDR` | `:8040` | listen address |
| `COMPASS_DATA` | `/data` | tokens (`compass.db`), `models/`, `cache/` (the result and audio caches and the usage slots: disposable, keep out of backups) |
| `COMPASS_MODEL_DIRS` | | colon-separated read-only directories searched for model files by name first |
| `COMPASS_DEVICE` | `cpu` (`auto` in the cuda image: cuda when a GPU is visible) | `cpu` leaves a visible GPU alone |
| `COMPASS_TEXT_QUANT` | `IQ4_XS` | or `Q4_K_M` (0.26 GB larger, and repacked into a second 1.3 GB copy on AVX2 CPUs; speed on mainline CPU was within noise) |
| `COMPASS_VISION` | `1` | `0` skips the vision projector (saves 0.7 GB RAM; `file_facts` then needs text) |
| `COMPASS_THREADS` | `min(4, cores-2)` | chat model threads (they sleep rather than spin when waiting, so speech, faces and other apps sharing the CPU do not stall generation; more threads speed up prompt reading on an idle box) |
| `COMPASS_EMBED_THREADS` / `COMPASS_WORKER_THREADS` | `2` / `2` | e5 threads / ONNX threads (SigLIP2) |
| `COMPASS_VOICE_THREADS` | `2` | threads of each voice; two read about seven times faster than real time |
| `COMPASS_SLOTS` | `2` | parallel chat slots; `later` work may use all but one |
| `COMPASS_CONTEXT` | `16384` | chat context, shared by the slots |
| `COMPASS_GPU_LAYERS` | `99` | cuda only |
| `COMPASS_CACHE_MB` / `COMPASS_AUDIO_CACHE_MB` | `512` / `1024` | cache caps (least recently used goes first) |
| `COMPASS_DEBUG_RAW` | `0` | `1` logs model answers that could not be read, which can hold private text; for developers only |

