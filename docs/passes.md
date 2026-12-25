# Writing a pass

The chain is `CHAIN` in `src/seriesdub/passes/__init__.py`: name, switch in `[passes]`, what it
needs and uses, whether it needs the GPU, and which settings change its result. An implementation
is a module with two names:

```python
VERSION = 1  # raise it when the same input gives a different result


def run(ctx: PassContext) -> PassResult: ...
```

`ctx` offers the validated configuration, the manifest, the results of earlier passes, a work
folder, `progress`, `log` and `check_cancel`. Read a track through `ctx.media(track)`, not through
`track.path`: an earlier pass may have repaired it.

`PassResult` says what was made:

- `tracks`: new tracks for the MKV.
- `track_updates`: what happened to an existing track, such as a repaired file or a sync report.
- `outputs`: other files that later passes read. **Name them all.** A file that is not named is not
  checked, and later passes will not notice when it changes.
- `flags`: for the exceptions list. Give `at_s` when it concerns a moment in the episode.
- `metrics`: anything worth showing.

Raise `PassError` for an expected failure, with `retryable=True` only when trying again may help.
Prefer a result with flags over an error: one bad line should not cost the episode its dub.

## Model stages

These go through `passes/adapter.py`, which calls a worker function

```python
def stage(series: Path, source: Path, episode: Path, config: dict) -> dict
```

in a container or subprocess chosen by `config/runtimes.toml`. `config` is the merged
`series.toml` with `[series]` flattened into it; `config["_manifest"]` names the track list to
read. Workers import no orchestrator code.
