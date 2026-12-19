# Changelog

## 0.4.0 - first public release

- Runs language, embedding, vision, voice and face models on your own machine. Nothing is sent elsewhere.
- Works on a CPU. An image for NVIDIA GPUs is there too, as an experiment: it has not been run on a card yet.
- For Lighthouse: article summaries, front page and section texts, digests and translation.
- For Harbour: summaries of mail threads, one-line summaries of newsletters, reply suggestions and recipes from text.
- For Drift: facts and name suggestions for documents, and writing help in the page editor (fix, shorten, simplify, change tone, summarize, continue, turn into a list or table).
- Text and picture embeddings, so apps can search by meaning.
- Face detection and embeddings for grouping photos by person.
- Reads text aloud in English voices, streamed sentence by sentence, with timings to follow along.
- A person waiting always goes before background work, and apps take turns.
- Streams answers as they are written and caches results.
- One token per app, usage per app, and detailed metrics for an admin.
- Downloads its models on first start, with checksums, and turns on each feature as soon as it is ready.
