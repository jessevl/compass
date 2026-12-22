# Compass API (v1)

Compass is the suite's AI companion service. Apps (Lighthouse, Drift, Harbour) send it small jobs; it runs local models and answers. This file is the contract every app builds against. Change it only together with the apps that use it.

Principles:

- **Optional.** Every app works fully without Compass. An app shows an AI feature only when `GET /v1/capabilities` lists what it needs. No greyed-out buttons, no error states for a missing Compass.
- **Fast and light.** Background work is precomputed; on-demand work streams and starts within ~0.5 s on the GPU. No AI code inside the apps: they call Compass from their **server**, never from the browser.
- **Small details, not AI first.** No chat. Tasks, not prompts: prompts, grammars, model choice and caching live here.
- **Local only.** Nothing leaves the box. Logs keep counts and timings, never input text.
- **Machine text is always marked** by the apps (Frameer's AI mark); Compass returns `model` with every text result so the mark can say who wrote it.

## Transport

- Base URL from the app's env: `<APP>_COMPASS_URL` (e.g. `http://compass:8040`), token in `<APP>_COMPASS_TOKEN`. Both empty → the app has no Compass. Standalone apps may also take them in Settings, Compass (address, token, Test).
- `Authorization: Bearer <token>` on every call except `GET /v1/health`. Tokens are per app (`compass token add lighthouse`); an admin token manages tokens.
- `X-Priority: now | later`. **now** = a person is waiting: jumps the queue, one model slot is always kept free for it. **later** = background: fills idle capacity. Default `later`. Within a priority the apps take turns by token: a free slot goes to the waiting app that was served longest ago, first come within one app, so one app's backlog (Lighthouse summarising a thousand stories) never keeps another app's work waiting behind all of it. While any `now` call runs (text, speech, faces, embeddings), background text work waits, and a non-streamed background text task already running is stopped and started again afterwards (its caller only sees it take longer), so on a CPU a `now` call gets the whole machine. Background speech waits between sentences the same way.
- Cancelling: closing the connection stops the work (the model stops generating, speech stops after the current sentence), for `now` and `later` alike. Apps should close requests they no longer need.
- JSON in and out (`Content-Type: application/json`), except `/v1/faces` and image embeddings (raw JPEG/PNG/WebP body or base64 in JSON) and `/v1/speak` (audio out).
- Streaming: text tasks accept `"stream": true` (only sensible with `now`). The answer is `text/event-stream`: `event: delta` with `{"text": "..."}` chunks of the human-readable output as it is written, then one `event: done` with the same JSON body a non-streamed call returns, or `event: error`. The deltas concatenate to plain text, one item per line: `summary` the dek then the three points; `cover` the paragraphs, in one piece at the end; `digest` the lines without their story numbers; `section` the intro; `translate` the text itself (paragraphs separated by blank lines); `rewrite` the blocks, separated by blank lines (`summarize`: the one text); `thread_gist` its sentences, one per line; `mail_line` the line; `recipe` title, `• ` ingredients, steps; `quick_replies` the replies; `file_facts` its `line`. A cached result streams only the `done` event.
- Errors: JSON `{"error": {"code": "...", "message": "..."}}`. `400 bad_input`, `401 unauthorized`, `403 forbidden` (admin tokens over the API, below), `404 unknown_task` (or `not_found` for audio and tokens), `413 too_large` (body over 8 MiB, image over 16 megapixels, speech text over 20,000 characters), `422 unsupported` (e.g. a language a task does not do), `500 model_error` (the model's answer could not be read, even after one retry, or the model failed on input that passed Compass's checks), `503 busy|loading` with `Retry-After` (seconds: 2 for `now`, 30 for `later` when busy; 30 while loading). In a stream that has started, an error arrives as `event: error` with the same body. Apps treat any failure as "no AI result this time" and retry `later` work with backoff; they never show the error to a person except in Settings.
- Caching: Compass caches results by `sha256(task, task_version, model, canonical input)` (text tasks, embeddings, faces; speech as audio files). Repeat calls are instant. `"cache": false` skips it (`?cache=0` for `/v1/faces`). The cache is disposable (excluded from backups), capped by size, least recently used first. Apps still store what they show with their own records (sync, offline, edition binding).
- Limits: request body ≤ 8 MiB (`413` above); images ≤ 16 megapixels (`413 too_large` above; Compass reads the image header before decoding); text inputs are capped per task (below); longer input is cut by Compass (head first, then a tail for long reads), never rejected. Word caps count words the way the model's tokens grow: each CJK, kana, Hangul or Thai character counts as a word, and a run of more than 12 characters without a space (a URL, a blob) counts one word per 12 characters. One-line fields are cut too: `title` 40 words, `dek` 60, `subject` 40, `heading`, `from`, `to`, `name` 20, `me` 10, `source` 10.

## Health and capabilities

`GET /v1/health` → `{"status": "ok"|"loading", "ready": true|false, "version": "0.7.0"}` (no auth; for compose health checks). Always HTTP 200 while the process runs; `loading` and `ready: false` until every model is ready (a readiness signal; apps still go by capabilities, which list each feature as soon as its own model is ready). `compass health` exits 0 while the process answers (the image's health check); `compass health --ready` only once `ready` is true.

`GET /v1/capabilities` →

```json
{
  "version": "0.7.0",
  "device": "cpu",
  "models": {"text": "Qwen3.5-4B", "embed_text": "multilingual-e5-small", "embed_image": "siglip2-base", "voice": "Pocket TTS", "faces": "YuNet-2023mar+SFace-2021dec"},
  "tasks": ["summary", "cover", "section", "digest", "translate", "file_facts", "rewrite", "thread_gist", "mail_line", "recipe", "quick_replies", "continue", "reshape"],
  "vision": true,
  "embed": {"text": {"dims": 384}, "image": {"dims": 768}},
  "voices": [{"id": "en-charles", "name": "Charles", "lang": "en-GB", "gender": "male"}, {"id": "nl-alba", "name": "Alba", "lang": "nl-NL", "gender": "female"}],
  "faces": true,
  "loading": [{"name": "text", "model": "Qwen3.5-4B", "stage": "download", "progress": 0.42}]
}
```

`device` is what the models really run on. `device_note` is there only when Compass was given a graphics card that does not start (a driver problem on the server): one sentence for an admin, while `device` is `cpu`. `GET /v1/metrics` has both too.

Anything still downloading or loading is listed in `loading` (`name` is the capability: `text`, `vision`, `embed_text`, `embed_image`, `voice` (English), `voice_nl` (Dutch), `faces`; `stage` is `download`, `verify` or `load`; `progress` 0..1, meaningful for download and verify) and missing from the lists above until ready. Apps re-read capabilities at start and every 10 minutes, and when a call answers `503 loading`.

## Text tasks: `POST /v1/text/{task}`

Body: `{"input": {...}, "stream": false, "cache": true}`. Answer: `{"task": "...", "model": "Qwen3.5-4B", "output": {...}, "ms": 2140, "cached": false}`.

All tasks run with thinking off and constrained output (grammar or JSON schema), so `output` always has the documented shape. `lang` is a BCP-47 primary tag (`en`, `nl`, …); when omitted Compass detects it. Prose is written in the input's language unless a task says otherwise.

| Task | Input | Output | Notes |
|---|---|---|---|
| `summary` | `title`, `text` (≤ 900 words used: 780 from the start and 120 from the end of longer texts), `lang?` | `lang`, `dek` (one sentence, ≤ 30 words), `points` (exactly 3 short sentences), `topics` (1–3 lower-case ASCII tags, asked in English; the model sometimes uses the article's language) | Lighthouse long reads. Prose in `lang`. |
| `cover` | `date`, `stories: [{n, title, dek, source, facts?: [string], told?}]` (≤ 60, most important first; `facts` ≤ 6 of ≤ 60 words are read, `told` is how many of the reader's sources carry the story), `lang?` | `paragraphs: [[{text, stories: [n]}]]` (sentences in reading order), `picked: [n]` | The editor's note on Today's front page, about 80 to 150 words: the main story, two others, and a closing sentence that names two or three more (it alone cites several stories). Compass picks the stories from the app's ranking, writes, holds every sentence against the facts of its story, writes once more when something is wrong, keeps the best version of each story, and leaves out what is still wrong. About 10 to 30 model calls, so ask for it with `later`, on a graphics card. No URLs from the model. `lang` is the language of the note (default: the stories' main language). |
| `section` | `heading`, `stories: [{n, title, dek}]` (≤ 60), `lang?` | `intro` (≤ 2 sentences), `stories: [n]` (the order to show; every given number exactly once — ones the model leaves out follow in the app's order) | Section intro on an inside page. |
| `digest` | `from`, `to`, `stories: [{n, title, dek, source, date}]` (≤ 80, most important first), `lang?` | `lines: [{text, stories: [n]}]` (≤ 5; 1–2 stories per line, about one subject) | "While you were away". |
| `translate` | `text` (paragraphs separated by blank lines, ≤ 4000 words), `to`, `from?` | `text`, `from` (`und` when unclear) | Keeps paragraph count exactly (grammar-enforced, about 350 words per step); streams paragraph by paragraph. `from` = `to` returns the text unchanged. `422` for a `to` Compass does not know. |
| `file_facts` | `name`, `mime`, `text?` (≤ 600 words) or `image?` (base64 JPEG/PNG/WebP of the first page, when there is no text; scaled to 1024 px) | `kind` (`invoice`, `receipt`, `letter`, `contract`, `statement`, `ticket`, `manual`, `form`, `photo_of_document`, `other`), `from?`, `date?` (YYYY-MM or YYYY-MM-DD), `amount?` (`{value, currency}`: number, ISO 4217 code), `line` (≤ 12 words), `suggested_name?` (no extension; only when `name` looks machine-made, like `scan0001`, `IMG_2041`, `document(3)`) | Drift. `image` needs `vision: true` (else `422`). |
| `continue` | `text` (the page above the caret: its last 600 words are read), `title?`, `lang?` | `text`: one paragraph (about 60 words; one that runs past 80 is cut at a sentence end) | Drift's page editor, "Continue writing". The next paragraph in the author's own voice and tone; does not repeat or sum up what is there, does not invent names, numbers or dates. Written in the text's language. Streams the paragraph. |
| `reshape` | `to` (`list`, `todo` or `table`), `blocks: [string]` (1–100 texts in reading order; ≤ 600 words read), `lang?` | `list`/`todo`: `items: [string]` (1–15, one line each); `table`: `rows: [[string]]` (a header row, then 1–12 rows, all as wide as the header: 2–5 cells of ≤ 80 characters) | Drift's page editor, "Turn into". The same facts as list items, to-dos (each starting with its action) or a table whose first column names the things compared. Keeps names, numbers, dates and links; adds nothing (an unfilled cell is "-"). A markdown rule line under the header is dropped. A table that misses numbers or days of the text, or has no header row, is written again (up to three times) and the best one counts. Streams the items, one per line; a table (`a | b`) comes in one piece at the end. |
| `rewrite` | `mode` (`fix`, `shorter`, `simpler`, `formal`, `casual` or `summarize`), `blocks: [string]` (1–100 texts in reading order: a page's paragraphs, headings and list items; line breaks inside a block become spaces), `lang?` | `blocks: [string]`: one per block in, in the same order (`summarize`: exactly one) | Drift's page editor. `fix` corrects spelling, grammar and punctuation only; `shorter` says the same in fewer words; `simpler` uses plain words and short sentences; `formal` and `casual` change the tone (Dutch, German and French address the reader with u/je, Sie/du, vous/tu). Every mode keeps facts, names, numbers, dates and links, and writes in the text's own language. One numbered line per block, grammar-enforced, so headings and list items stay what they are. Empty blocks come back empty; blocks past the first 600 words (whole blocks only) come back unchanged, as does a block whose rewrite strays from what the mode allows (for `fix` more than 20–25% in length, for `shorter` a longer text). `summarize` reads ≤ 1500 words and writes one paragraph of at most a quarter of the words (25–120). |
| `thread_gist` | `messages: [{from, sent, text}]` (oldest first, ≤ 20, each ≤ 300 words; about 3000 words in all, older messages shortened first), `me` (the reader's name) | `gist`: two or three short sentences (each ≤ 20 words, one paragraph) | Who asks or proposes what, what was answered or decided, and what is still open for the reader (only when something is). Refers to the reader as "you": a message whose `from` contains `me` is shown to the model as from "you", and where the model still writes the reader's name, Compass puts "you" (English, with the verb after it in agreement: "Sam says" → "you say", "Sam still has" → "you still have"; "Sam's" → "your") or "je" (Dutch; "jou" after a preposition, "je hebt"/"je bent" for "Sam heeft"/"Sam is") in its place. Apps pass the reader's name as `me` and their own messages' `from` with that name. Quoted text is stripped. |
| `mail_line` | `subject`, `from`, `text` (≤ 600 words) | `line` (≤ 20 words) | Updates and newsletters: what is in it, each item with its own date or price. |
| `recipe` | `text` (≤ 2000 words), `url?` | `title`, `servings?` (integer), `ingredients: [string]`, `steps: [string]` | Harbour Meals. Never invents quantities not in the text. `422 unsupported` when the text holds no recipe. |
| `quick_replies` | `subject`, `from`, `text` (≤ 600 words), `me`, `lang?` | `replies: [string]` (0–3, each ≤ 12 words) | Empty when the mail asks nothing. Written as the reader, in the mail's language. Never commits the reader to anything the mail does not give: the model is told the mail's own days, times and amounts and shown a worked example that answers "when suits you?" with a question back; a reply that still names a day, date, time, number or amount not in the subject or text is dropped, and when one was, the replies are written once more, told what to leave out. Not streamed as written (they are checked first): a stream gets the checked replies at once. |

Task versions are part of the cache key; a prompt change bumps the task's version.

## Embeddings: `POST /v1/embed`

- Text: `{"space": "text", "mode": "passage"|"query", "texts": ["...", ...]}` (≤ 64 texts, each ≤ 512 tokens; longer is cut) → `{"model": "multilingual-e5-small", "dims": 384, "vectors": [[...], ...]}`. e5 prefixes (`query: ` / `passage: `) are added by Compass; `mode` defaults to `passage`. Vectors are L2-normalised float32 (JSON numbers).
- Image space: `{"space": "image", "images": ["<base64 jpeg>", ...]}` (≤ 16; JPEG, PNG or WebP) or `{"space": "image", "texts": ["a dog on the beach"]}` (≤ 64; a search query in image space, any language) → `{"model": "siglip2-base", "dims": 768, "vectors"}`. Normalised; cosine = dot product. One image may also be sent as the raw body with `Content-Type: image/jpeg` (or png, webp). The first text query after 5 idle minutes takes about 2 s longer (the text tower loads on demand).
- Apps store vectors themselves (as float16 or float32 blobs) and do their own nearest-neighbour search. Store `model` with them; when capabilities report a different model, re-embed in the background.

## Faces: `POST /v1/faces`

Body: the image (JPEG/PNG/WebP, the app's 768 px preview) as the raw body, `Content-Type: image/jpeg` (or `application/json` with `{"image": "<base64>"}`). Query: `?image_embedding=1` to also return the image-space vector (one call serves Drift's People and picture search); `?cache=0` neither reads nor writes the cache.

Answer:

```json
{
  "model": "YuNet-2023mar+SFace-2021dec",
  "width": 768, "height": 512,
  "faces": [{"box": [x, y, w, h], "landmarks": [[x, y], ...5], "score": 0.93, "quality": 0.71, "embedding": "<base64 float32 x128>"}],
  "image_embedding": {"model": "siglip2-base", "vector": "<base64 float32>"}
}
```

`box` and `landmarks` are fractions of the image size; landmarks are right eye, left eye, nose tip, right and left mouth corner (YuNet's order). `embedding` is SFace's 128 floats, unit length, little-endian float32 in base64 (Drift stores them as float16). This format is pinned byte for byte by two tests with the same fixture: `TestEmbeddingWireFormat` here (`internal/server/embedding_wire_test.go`) and `TestCompassEmbeddingWire` in Drift (`backend/internal/faces/wire_test.go`). Faces are sorted by score, best first; faces under 24 px are dropped. **Parity rule:** apps store embeddings and compare new ones with them, so the pipeline must keep giving the same numbers: the same models, thresholds (score 0.8, NMS 0.3), padding, BGR order, alignment template, quality measure and normalisation. Change any of these only together with Drift, which then has to scan its photos again. A parity test in Drift checks it against a running Compass (box IoU ≥ 0.95, embedding cosine ≥ 0.995).

## Voice: `POST /v1/speak`

Body: `{"text": "...", "voice": "en-charles", "lang": "en", "format": "opus"|"mp3"}`. Only `text` is needed. Text ≤ 20,000 characters (`413` above). `format` defaults to `opus`.

Compass reads English and Dutch. Each voice speaks one language, the primary tag of its `lang` in capabilities; the first voice of a language is its default.

- `lang` is the text's language; without it Compass detects it, and takes the voice's language, or English, when it cannot tell.
- Without `voice`, the language's default voice reads the text.
- `422 unsupported`: no voice speaks the language, or the voice asked for speaks another one. `400 bad_input`: an unknown voice. `503 loading`: the language's files are not there yet.

In Dutch, numbers, times, dates, amounts, units and short forms ("22.30 uur", "€ 2,50", "bijv.") are spoken as words. The voices have one speed; a player changes it.

The voices run on the processor, also with a card, and a language's process runs only while it is used and for five minutes after. Its start adds about 0.3 s to the first sound.

Answer: audio, streamed as it is spoken (`Content-Type: audio/ogg` for opus, `audio/mpeg` for mp3, chunked). The first sound should be there within 0.5 s on CPU for `now`. Errors before it answer as JSON as usual; when speech fails after the audio has started (busy, the voice model failing), the response is aborted (the connection is reset, there is no clean end of the chunked body), so a client never mistakes cut-short audio for the whole text, and nothing is cached. Closing the connection stops the speech and frees its slot at once. Headers: `X-Compass-Model`, `X-Compass-Duration-Ms` (only when cached, i.e. known up front). Cached by text + voice + format; a repeat call is a file read.

Opus is 32 kb/s mono Ogg, MP3 48 kb/s mono, both at 24 kHz. A long text is spoken sentence by sentence and each sentence takes a voice slot on its own, so a `now` call can go between the sentences of a long `later` one.

`POST /v1/speak?alignment=1` returns JSON instead, once the whole text is spoken: `{"format", "duration_ms", "sentences": [{"start_ms", "end_ms", "char_start", "char_end"}]}` so a reader can follow along; the audio itself is the same `/v1/speak` call without `alignment` (a file read once cached). Character offsets count Unicode code points of the text as sent.

## Metrics and usage

Counts and timings only: Compass never keeps any input to measure it. Counters and fixed-bucket histograms live in memory (since the process started); ten-minute usage slots per app and function are also kept for 8 days in `/data/cache/usage.db` (disposable, like the cache), so the windows below survive a restart. Reading costs a few `/proc` reads; `nvidia-smi` runs at most every 5 s and folder sizes are measured at most every 30 s. Neither call is logged.

**Functions** are what apps ask for: `text/<task>` (e.g. `text/summary`), `embed/text`, `embed/image`, `faces`, `speak`. An unknown task is not counted.

### `GET /v1/metrics` (admin token)

`?windows=1h,24h,7d` (any of them) adds `windows`. Answer:

```json
{
  "version": "0.7.0", "time": "2026-12-16T10:00:00Z", "started": "2026-12-16T08:00:00Z", "uptime_s": 7200,
  "device": "cpu", "cpus": 8, "ready": true,
  "config": {"slots": 2, "context": 16384, "threads": 4, "embed_threads": 2, "worker_threads": 2, "voice_threads": 2, "text_quant": "IQ4_XS",
             "vision": true, "gpu_layers": 99, "cache_mb": 512, "audio_cache_mb": 1024},
  "components": [
    {"name": "gateway", "role": "API, queues, cache and faces", "models": ["faces"], "running": true, "ready": true,
     "uptime_s": 7200, "restarts": 0, "pid": 1, "cpu_seconds": 41.2, "threads": 14, "rss": 98000000, "rss_anon": 61000000,
     "rss_file": 37000000, "rss_shmem": 0, "swap": 0, "weights": 38929000, "working": 59071000, "vram": null},
    {"name": "chat", "models": ["text", "vision"], "…": "…"},
    {"name": "embed", "models": ["embed_text"]}, {"name": "worker", "models": ["embed_image"]},
    {"name": "voice", "models": ["voice"], "running": false, "ready": true, "asleep": true}, {"name": "voice_nl", "models": ["voice_nl"]}
  ],
  "memory": {"rss": 5100000000, "weights": 4500000000, "working": 600000000,
             "container": {"memory": 5900000000, "limit": 0, "anon": 2100000000, "file": 3700000000}},
  "gpu": {"present": true, "devices": [{"index": 0, "uuid": "GPU-…", "name": "NVIDIA RTX A2000 12GB", "driver": "550.54.14",
          "util": 37, "mem_util": 12, "vram_used": 3271557120, "vram_total": 12878610432, "power": 31.45, "power_limit": 70,
          "temp": 48, "sm_clock": 1560, "mem_clock": 6000, "max_sm_clock": 2100, "fan": 30, "pstate": "P2"}],
          "processes": [{"pid": 91234, "name": "/app/llama-server", "vram": 3040870400, "uuid": "GPU-…", "component": "chat"}]},
  "buckets_ms": [10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 20000, 30000, 60000, 120000, 300000],
  "functions": {"text/summary": {
      "requests": 120, "ok": 112, "errors": 1, "cancelled": 2, "rejected": 5, "cached": 30, "preempted": 3, "items": 0,
      "tokens_in": 61000, "tokens_out": 7400, "compute_s": 410.5, "gen_s": 380.2, "tokens_per_s": 19.46, "in_flight": 1,
      "latency": {"count": 120, "sum_ms": 512000, "mean_ms": 4266.7, "p50_ms": 3700, "p95_ms": 9100, "p99_ms": 18000,
                  "buckets": [30, 0, 0, 0, 0, 0, 2, 20, 50, 15, 3, 0, 0, 0, 0, 0]},
      "queue_wait": {"…": "…"}, "first_output": {"…": "…"}}},
  "apps": {"lighthouse": {"…": "the same counters"}},
  "priorities": {"now": {"…": "…"}, "later": {"…": "…"}},
  "queues": {"chat": {"slots": 2, "busy": 1, "now": 0, "later": 3, "apps": {"lighthouse": {"later": 3}}},
             "embed": {"…": "…"}, "image": {"…": "…"}, "voice": {"…": "…"}},
  "now_active": false,
  "models": [{"id": "text", "title": "Qwen3.5-4B", "component": "chat", "state": "download", "size": 2477053088,
              "on_disk": 1040000000, "location": "", "memory": 0,
              "transfer": {"stage": "download", "bytes": 1040000000, "total": 2477053088, "speed": 23000000, "eta_s": 63},
              "error": "GET …: 503 Service Unavailable", "error_at": "2026-12-16T09:58:00Z", "failed_attempts": 1}],
  "disk": {"path": "/data", "size": 1000000000000, "free": 400000000000, "models": 4700000000, "models_shared": 0,
           "cache": 41000000, "audio": 120000000, "usage": 300000, "tokens": 20480},
  "windows": {"24h": {"functions": {"text/summary": {"…": "…"}}, "apps": {"lighthouse": {"…": "…"}}}}
}
```

- **Components** are Compass's processes: the gateway (the Go process: API, queues, cache, faces), `chat` and `embed` (llama-server), `worker` (Python, ONNX: picture search), and `voice` and `voice_nl` (Pocket TTS, English and Dutch). `asleep` is there for a voice that is ready but does not run, because nothing is read aloud. `cpu_seconds` is user plus system time since the process started (a reader takes the difference between two reads; it starts again from 0 after a restart, which `restarts` and `uptime_s` show). Memory is from `/proc/<pid>/status`: `rss` resident, `rss_anon` private (heaps, KV cache, buffers), `rss_file` file pages (llama.cpp maps its model files). `weights` is the size of the component's models as far as its `rss` holds that much, and `working` the rest (context and KV cache, compute buffers, the runtime): an estimate, since the ONNX worker holds its weights as private memory. A component that is not running has `running: false` and zeros. `memory.container` is the container's cgroup v2 count (page cache included), absent outside a container.
- **GPU** comes from `nvidia-smi --query-gpu=…` and `--query-compute-apps=…` (the NVIDIA container toolkit puts `nvidia-smi` in the container with the card). No card or no `nvidia-smi`: `present: false` and empty lists; an `nvidia-smi` that fails: `error`. Optional readings a card does not give are `null` (`fan`, `power` on some cards). Bytes for VRAM, watts, °C, MHz, percent. `vram` per component comes from the processes: by PID when the driver gives Compass's own, else by name (a container usually sees the host's PIDs): `python` is the worker, and of two `llama-server`s the larger is the chat model.
- **Counters** (`functions`, `apps`, `priorities`, and `windows`): `requests` = `ok` + `errors` + `cancelled` + `rejected`. `rejected` is `503 busy` or `loading`; `cancelled` the caller went away; `errors` everything else that failed (a stream that ended with `event: error` included). `cached` were answered from the cache. `preempted` counts background runs stopped for a `now` call and started again. `items`: texts or images embedded, pictures for faces, sentences spoken. `tokens_in`/`tokens_out` are the text model's prompt and answer tokens (a retried or preempted run counts again); `gen_s` is the time it spent writing (after its first token), `tokens_per_s` = `tokens_out` / `gen_s`. `compute_s` is time holding a model slot (faces: the analysis). Histograms are in milliseconds: `latency` (the whole request), `queue_wait` (waiting for a slot, and for background work, waiting for people's work to finish), `first_output` (streamed text: the first text; speech: the first audio ready). `buckets` (only in the totals) are counts per bucket, the bucket bounds in `buckets_ms` plus one above the last; percentiles are estimated within a bucket, and anything above the last bound reads as that bound. `in_flight` (functions only) is calls running now.
- **Windows** are the ten-minute usage slots that start within the last hour, 24 hours or 7 days (so up to ten minutes more), merged; without `buckets` and `in_flight`.
- **Queues** are each model's slots now: `busy` slots taken, `now` and `later` calls waiting, and per app. `now_active` is true while a `now` call runs (background text waits).
- **Models**: `state` is `waiting` (not started), `download`, `verify`, `load`, `ready`, `failed` (tried again later; `error`, `error_at`, `failed_attempts` say why and how often) or `off` (not used: the vision projector with `COMPASS_VISION=0`). `size` is the pinned files' size, `on_disk` what is there now (a partial download included), `location` `data` (`/data/models`), `shared` (a read-only `COMPASS_MODEL_DIRS` folder) or empty. `transfer` (while downloading or checking): bytes, total, `speed` in bytes per second, smoothed, and `eta_s`. `memory` is the model's share of its component's `weights` while it is loaded (shared out by size, so a component's models add up to its `weights`).
- **Disk**: the `/data` volume's `size` and `free` (what a normal user may still write), and what Compass keeps on it: `models`, the result `cache`, the `audio` cache, `usage` and the token store (`tokens`). `models_shared` are model files used from read-only folders, which may be on another disk.

### `GET /v1/usage` (any token)

An app's own usage, for its Settings: the last 24 hours and 7 days (ten-minute slots, as above). An admin token may ask for an app with `?app=<name>`; an app token asking for another app gets `403 forbidden`.

```json
{"app": "lighthouse", "windows": {
  "24h": {"total": {"requests": 310, "ok": 300, "…": "…", "latency": {"count": 310, "p50_ms": 3100, "p95_ms": 8800, "…": "…"}},
          "functions": {"text/summary": {"…": "the same counters"}, "embed/text": {"…": "…"}}},
  "7d": {"…": "…"}}}
```

## Running it

- One image, `ghcr.io/jessevl/compass:<version>`; `device` is `cuda` when a GPU is visible and starts, else `cpu`. Models are downloaded into `/data/models` on first start (pinned URLs and sha256), or found there already. Each model downloads on its own: one that cannot be fetched is tried again later (after 1, 2, 4 … up to 30 minutes) without holding up the others. A download that receives nothing for 2 minutes is dropped and resumed. `/data/cache` holds the disposable cache.
- Listens on `:8040` inside the container. Under Yard it sits on a private Docker network shared with the apps that use it, never published, never behind the proxy. Standalone it binds `127.0.0.1:8040`.
- `compass serve`, `compass token add <app>` (prints the token once; `--admin` for an admin token), `compass token list`, `compass token revoke <app>`, `compass health`.
- Admin tokens may also manage app tokens over HTTP: `GET /v1/tokens`, `POST /v1/tokens/{app}` (→ `{"app", "token"}`; creates or replaces), `DELETE /v1/tokens/{app}`. Each `GET /v1/tokens` entry is `{"app", "admin", "created", "last_used", "fingerprint"}`, where `fingerprint` is the first 16 hex characters of the token's SHA-256: enough to check a held token is current, never enough to use one. App names are stored lower-case (`Harbour` is `harbour`), 1–32 of `a-z`, `0-9`, `-`, `_` (`400` otherwise). Admin tokens, and the name `admin`, are managed with the `compass token` command only: the API answers `403 forbidden` for them, so an admin token cannot replace or revoke an admin token, its own included.
- Stopping: on SIGTERM Compass stops taking requests, waits up to 7 s for those in flight, then stops the models (Docker's default stop timeout is 10 s).
- The image runs as user `compass` (uid 10001, gid 10001); `/data` must be writable by it ([running.md](running.md#first-start-and-storage) covers volumes that belong to root).
- Idle: models stay loaded (the GPU idles at its lowest power state anyway), except the image-space text tower, which loads for searches and leaves after 5 idle minutes. Background (`later`) work runs as soon as a slot is free, leaving one slot for `now`; on CPU there is no gain in gathering it.
