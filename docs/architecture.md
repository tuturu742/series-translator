# Architecture

One process, the orchestrator, walks each episode through a fixed chain of passes. Heavy passes run
as separate worker processes or containers. Everything it knows is in files under the root, so it
can be killed at any time and continues where it was.

| File | What it is |
|---|---|
| `series/<show>/series.toml` | which passes run, and their settings |
| `episodes/<id>/manifest.json` | the tracks found in the source and sidecars, and the pass plan |
| `episodes/<id>/state.json` | the record of each pass: status, input hash, result, error |
| `episodes/<id>/overrides.json` | track dispositions a person forced |
| `run/jobs.sqlite` | queue, events and exceptions, for the console; losing it loses no results |
| `run/gpu.lock`, `run/orchestrator.lock` | locks, freed by the kernel when their holder dies |

## When a pass runs again

A pass has an input hash: its version, the `series.toml` sections it reads, forced track
dispositions where they matter, and the output hashes of the passes before it. It runs when that
hash changed or when one of its output files is missing or different. So editing `[mux]` repackages
an episode in seconds and does not translate it again.

Two choices are deliberate:

- **The knowledge base is not part of the hash.** Every episode adds to it, so including it would
  translate episode 1 again after episode 2, without end. Use `seriesdub-dbg translate --force`.
- **Files are compared by size and by their first and last MiB**, not by date or full content.
  Copying a library must not repeat days of GPU work.

## Failures

A pass needs some passes (`needs`) and merely profits from others (`uses`). When something in
`needs` did not finish, the pass is `blocked`; when something in `uses` did not, it does without.
Packaging needs only the inventory, so an episode always comes out with whatever succeeded.

Only failures marked retryable are repeated. Anything else goes to the exceptions list at once.
Resolved exceptions stay resolved when the same thing is reported again.

## The GPU lease

One heavy pass runs at a time per root, guarded by an `flock` on `run/gpu.lock`. The worker process
inherits the lock's descriptor. If the orchestrator is killed while a worker still runs, the GPU
stays leased until the worker ends.
