# Wiki and translation workers

Configure each series with its source and target languages. The two workers run independently. A translation can use an existing index or run without wiki context.

```toml
[series]
source_lang = "en"
target_langs = ["ru", "sv"]

[passes]
wiki_enrichment = true
translate_subs = true

[wiki]
enabled = true
languages = ["en", "ru", "sv"]
seed_glossary = true
spoiler_guard = "strict_season"

[llm]
endpoint = "http://127.0.0.1:8080/v1/chat/completions"
model = "local"
timeout = 180
batch_size = 16
```

## Prepare local sources

Put UTF-8 files under `kb/wiki/sources/en/`, `ru/` or `sv/`. Accepted formats include plain text, Markdown, HTML, and MediaWiki XML exports with a main-namespace revision text. For ZIM files install `zimdump` in the worker and provide temporary space for extraction. ZIM import reads extracted HTML files with .html or .htm extensions. Use trusted archives.

A sample `en/Carrier.md` follows.

```markdown
# Carrier
max_season: 2
Carrier is the ship's name.
[[sv:Hangarfartyget]]
[[ru:Авианосец]]
```

The title comes from a Markdown heading, XML page title or filename. Explicit language links align pages. The indexer rebuilds `kb/wiki/index.sqlite` with SQLite FTS5, replacing it after successful ingestion. It also writes `interwiki_map.json`. Each batch retrieves up to three ranked chunks from the source and target languages.

Use integer `max_season` or `spoiler_tier` lines. Both specify the earliest season that may use this page. The default `warn_only` reports later-season context. `strict_season` excludes tagged future pages and terms. `off` disables the warning. An episode without SxxE numbering counts as season zero. Untagged pages and the optional hand-maintained `kb/lore_summary.md` (first 1,800 characters) are always eligible. Review those for spoilers before use.

## Review terminology

Page titles and translated names seed unlocked terms. Translation can propose terms appearing in the input. Conflicting proposals go to `kb/pending_terms.json`. Edit `kb/glossary.json` to resolve differences and set `locked` to true for confirmed entries. Existing translations stay in place until edited. Rebuilding the wiki retains the accumulated glossary, including terms from removed pages. Content-addressed snapshots of the previous glossary live in `kb/history/`. The `aliases` table in `kb/entities.sqlite` mirrors names, first recorded episode, lock state and wiki titles.

## Translate

Start a llama.cpp-compatible chat server. The worker sends transcript batches, matching terms, lore, wiki excerpts and selected references to the configured endpoint. Use a trusted endpoint reachable from the worker. In a container, loopback normally refers to the container itself. The worker does not download models.

Instead of running a server yourself, name a GGUF model in `config/runtimes.toml`. A llama.cpp container then runs only during the translation pass and frees its memory for the other models afterwards:

```toml
[llm_server]
model = "/path/to/model.gguf"
```

Gemma 4 26B-A4B (Q4) is a good start. On 140 lines per direction it scored as well as Gemma 4 31B and slightly better than Qwen4 35B-A3B (COMET against human subtitles).

Languages the file already has are not translated again. `overwrite_existing` in `[subtitle_policy]` and `overwrite_existing_dub` in `[audio_policy]` change that. Existing text subtitles in a target language, also those of a language that only lacks a dub, serve as reference.

With ASR enabled, the worker reads `work/transcript.json` and optional `work/base_dubs.json`. An episode without subtitles in the spoken language gets them from that transcript. Without ASR the worker uses a source-language text subtitle or one with unknown language. Select subtitle tracks as bases to include their aligned wording as references. FFmpeg must be available to extract subtitles. Image subtitles require OCR beforehand.

The server must support JSON schema output, which fixes the number of lines in a reply. Each batch also sees the last eight lines before it. Each target gets a draft translation, then a second request for polished subtitles, timed speech text and term suggestions. The worker checks line counts and preserves cue boundaries and speaker labels. It writes `work/generated/<lang>.srt` and `work/<lang>.json`. If a reply is malformed or has the wrong number of lines, the worker retries that request once. On a second failure it divides the batch in half and translates each part in order. A single line that fails both attempts stops the stage.

Completed batches and split decisions are saved under `work/translation_batches/`. After an interruption the worker reuses matching results, including terminology proposals. A change to the lines, retrieved context, references, prompts or model settings invalidates affected results. Remove this cache before rerunning translation if you replace a model without changing its configured name. Lower the batch size for small context windows. Language accuracy, pronunciation, actual speech duration and glossary adherence depend on the models.

Run `python3 -m unittest tests.test_knowledge` for offline tests. They exercise XML, Markdown, HTML, SQLite, conflict handling and subtitle fallback with mocked model responses. ZIM extraction and live inference require separate validation.
