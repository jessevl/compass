# Changelog

## Unreleased

- For Lighthouse: a new editor's note for the front page. Compass picks the stories that matter, writes about them in short paragraphs, checks every sentence against its story and leaves out what does not hold.
- Apps: `cover` answers `paragraphs` and `picked` instead of `lines`, and reads `facts` and `told`.

## 0.6.0

- New, more natural voices: Pocket TTS takes the place of Kokoro.
- Reads Dutch aloud too, with numbers, times, dates and amounts spoken as words.
- The voices run on the processor and only while something is read aloud, so they take no graphics memory.
- "Dr.", "bijv." and initials no longer break a sentence in two.
- Smaller images: the one for a card takes 5 GB instead of 11, the one for the processor 0.6 GB instead of 1.6.
- Apps: voice ids changed, `speed` is gone, and `/v1/speak` takes `lang`.

## 0.5.0

- Runs on NVIDIA cards with 6 GB of memory: speech, pictures and text no longer push each other out of graphics memory.
- Says so when the graphics card does not start, instead of quietly running on the processor as if it were the card.
- Summaries, newsletter lines and to-do lists get fewer facts wrong, and the Dutch reads better.
- Newsletter lines keep the date or price of each item, in up to 20 words.
- Tables that lost numbers or their header row are written again before you see them.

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
