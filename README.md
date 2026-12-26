# SeriesDub Manager

Drop the episodes of a series into a folder and get one MKV per episode back, with the original
audio, repaired older dubs, new dubs in the characters' own voices, and subtitles, in English,
Russian and Swedish. Everything runs locally; the target is an AMD Strix Halo machine with 128 GB
of unified memory.

> **Status: early.** One real episode has gone from file to MKV with a new Swedish dub in cloned
> voices. It is understandable, but many lines overlap. Video cleaning and the wiki have not run on
> real data. See [Known limits](#known-limits).

## Install

Linux, [uv](https://docs.astral.sh/uv/) and FFmpeg are required.

```sh
uv tool install --editable .
export SERIESDUB_ROOT=~/seriesdub        # default: /srv/seriesdub
seriesdub-dbg init                       # commented global.toml and runtimes.toml
```

## Use

```sh
seriesdub-dbg new-series example-show    # writes series/example-show/series.toml
$EDITOR $SERIESDUB_ROOT/series/example-show/series.toml
cp Example.S01E01.mkv Example.S01E01.ru.srt $SERIESDUB_ROOT/series/example-show/inbox/
seriesdub                                # the console: watches every inbox and shows progress
```

Results appear in `series/<show>/episodes/<episode>/out/`. Files in the inbox are only read,
never moved or changed; keep them there while you want to be able to repeat passes.

**File names.** `S01E02`, `1x02` and anime-style ` - 02` are recognised. Dubs and subtitles belong
to the episode with the same number or the same leading name. Give their language in the name or
folder: `S01E01.ru.srt`, `S01E01.sv.forced.srt`, `Subs/rus/S01E01.srt`. Subtitles in old Russian
and Western encodings are converted to UTF-8.

**One episode different from the rest?** Put `S01E05.toml` beside it, with any sections of
`series.toml` except `[audio]` and `[llm]`: those name programs and servers, and the inbox is
where downloaded files go.

A pass that cannot run does not hold up the others. The episode is packaged with what is there,
the problem goes to the Exceptions list, and a later run adds the missing part.

## Debugging

`seriesdub-dbg --help` lists everything. The most useful:

```sh
seriesdub-dbg run                                  # bring everything up to date, then exit
seriesdub-dbg status example-show S01E01           # every pass and its error
seriesdub-dbg tracks example-show S01E01           # track ids, roles and languages
seriesdub-dbg track example-show S01E01 e2 --drop-track
seriesdub-dbg translate example-show S01E01 --force
seriesdub-dbg exceptions
```

Logs are in `series/<show>/logs/<episode>.log`.

## Known limits

- Dubbed lines are often longer than the original: in the first real episode, 42% did not fit their
  time at the default tempo cap, and 37% started over the previous line.
- Songs are found by a sound classifier and keep the original singing, without subtitles. Tried on
  few songs so far, so some may still be dubbed as speech.
- Matching voices across episodes has not been tried with real models. New Russian and English dubs
  have not been made from real episodes. Of the container images, only `workers/speech_worker` has
  been built and run.
- Short lines are sometimes given to the wrong speaker.
- Subtitles made for another cut are realigned; dubs made for another cut are left alone.
- Embedded cover art is not carried over.

## More

- [Architecture](docs/architecture.md) and [writing a pass](docs/passes.md)
- [Audio](AUDIO.md), [translation and wikis](KNOWLEDGE.md), [video](MEDIA.md)
- [The specification](seriesdub_manager_agent_ready_technical_specification.md)

## Development

```sh
uv sync
uv run pytest
uv run ruff check && uv run ruff format
```
