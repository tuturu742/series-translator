"""seriesdub-dbg: debugging and manual overrides. Day-to-day use belongs to the TUI."""

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

from pydantic import ValidationError

from . import diagnostics, passes, templates
from .config import ConfigError
from .models import EpisodeState, Manifest, Overrides
from .orchestrator import AlreadyRunning, Orchestrator, find_inputs, init_series
from .paths import Root


class UsageError(Exception):
    pass


def _series(root: Root, slug: str):
    series = root.series(slug)
    if not series.config.exists():
        raise UsageError(f"no series {slug!r} under {root.dir / 'series'}")
    return series


def cmd_init(root: Root, _args) -> int:
    for path, text in (
        (root.global_config, templates.GLOBAL),
        (root.runtimes, templates.RUNTIMES),
    ):
        if path.exists():
            print(f"kept {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    return 0


def cmd_new_series(root: Root, args) -> int:
    try:
        path = init_series(root, args.series, templates.SERIES)
    except FileExistsError as e:
        raise UsageError(f"{e} already exists") from e
    print(f"wrote {path}\ndrop episodes into {path.parent / 'inbox'}")
    return 0


def _orchestrator(root: Root) -> Orchestrator:
    orch = Orchestrator(root)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: orch.stop())
    return orch


def _exit_code(statuses) -> int:
    return 1 if any(s in ("failed", "pending") for s in statuses) else 0


def cmd_run(root: Root, args) -> int:
    if args.episode and not args.series:
        raise UsageError("an episode needs its series")
    if args.watch and args.series:
        raise UsageError("--watch covers every series")
    if args.series:
        _series(root, args.series)
    orch = _orchestrator(root)
    if args.watch:
        orch.run_forever()
        return 0
    statuses = orch.run_once(args.series, args.episode)
    for name, status in statuses.items():
        print(f"{name}: {status}")
    if not statuses:
        print("nothing to do (files changed in the last seconds are left for the next run)")
        return 1 if args.episode else 0
    return _exit_code(statuses.values())


def cmd_pass(root: Root, args) -> int:
    series = _series(root, args.series)
    inputs = find_inputs(series, args.episode)
    if inputs is None:
        raise UsageError(f"no episode {args.episode} in {series.inbox}")
    orch = _orchestrator(root)
    with orch.exclusive():
        status = orch.run_episode(series, inputs, args.command, args.force)
    state_path = series.episode(args.episode).state
    state = EpisodeState.load(state_path) if state_path.exists() else EpisodeState()
    if (result := state.passes.get(args.command)) is None:
        reason = "the configuration is invalid" if status == "failed" else "it is switched off"
        print(f"{args.command} did not run: {reason}", file=sys.stderr)
        return 1
    print(result.model_dump_json(indent=2))
    return 0 if result.status == "done" else 1


def cmd_status(root: Root, args) -> int:
    if args.episode:
        ep = _series(root, args.series).episode(args.episode)
        if not ep.state.exists():
            raise UsageError(f"{args.episode} has not been processed yet")
        for name, p in EpisodeState.load(ep.state).passes.items():
            print(f"{name:12} {p.status:12} {p.error}")
        return 0
    orch = Orchestrator(root)
    for j in orch.db.jobs(args.series):
        doing = f"{j['current_pass']} {j['progress']:.0%} " if j["status"] == "running" else ""
        print(f"{j['series']}/{j['episode']}: {j['status']} {doing}{j['message']}".rstrip())
    holder = orch.lease.holder()
    print("GPU: " + (f"leased to {holder['owner']}" if holder else "free"))
    return 0


def cmd_tracks(root: Root, args) -> int:
    ep = _series(root, args.series).episode(args.episode)
    if not ep.manifest.exists():
        raise UsageError(f"{args.episode} has no manifest yet; run inventory first")
    manifest = Manifest.load(ep.manifest)
    if args.json:
        print(manifest.model_dump_json(indent=2))
        return 0
    forced = Overrides.load(ep.overrides).tracks if ep.overrides.exists() else {}
    for t in manifest.tracks:
        note = f" [{forced[t.id]}]" if t.id in forced else ""
        lang = t.language or "??"
        print(f"{t.id:6} {t.kind:8} {t.role:10} {lang:3} {t.codec:18} {t.title}{note}")
    return 0


def cmd_track(root: Root, args) -> int:
    ep = _series(root, args.series).episode(args.episode)
    known = {t.id for t in Manifest.load(ep.manifest).tracks} if ep.manifest.exists() else set()
    if args.track not in known:
        raise UsageError(f"no track {args.track!r}; known: {', '.join(sorted(known)) or 'none'}")
    overrides = Overrides.load(ep.overrides) if ep.overrides.exists() else Overrides()
    if args.action == "clear":
        overrides.tracks.pop(args.track, None)
    else:
        overrides.tracks[args.track] = args.action
    overrides.save(ep.overrides)
    print("saved; it applies on the next run")
    return 0


def cmd_exceptions(root: Root, args) -> int:
    db = Orchestrator(root).db
    if args.resolve is not None:
        if not db.resolve(args.resolve):
            raise UsageError(f"no exception {args.resolve}")
        return 0
    rows = db.exceptions(args.all)
    if args.json:
        print(json.dumps([dict(r) for r in rows], ensure_ascii=False, indent=2))
        return 0
    for r in rows:
        at = "" if r["at_s"] is None else time.strftime(" @%H:%M:%S", time.gmtime(r["at_s"]))
        where = f"{r['series']}/{r['episode']} {r['pass']}{at}"
        print(f"#{r['id']} {r['severity']} {where} {r['kind']}: {r['message']}")
    return 0


def cmd_export(root: Root, args) -> int:
    series = _series(root, args.series)
    ep = series.episode(args.episode)
    if not ep.manifest.exists():
        raise UsageError(f"{args.episode} has no manifest yet; run inventory first")
    out = Path(args.output) if args.output else ep.work / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    try:
        if args.what == "frames":
            sheet = out / "contact-sheet.png"
            diagnostics.export_episode_contact_sheet(
                series.dir, ep.dir, sheet, timestamps=args.at or None
            )
        elif args.what == "sync":
            diagnostics.export_vad_sync_curve(ep.dir, out)
        else:
            diagnostics.export_speaker_similarity(series.dir, out, episode=ep.dir)
    except (RuntimeError, subprocess.SubprocessError) as e:
        raise UsageError(f"cannot export {args.what}: {e}") from e
    print(f"written to {out}")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="seriesdub-dbg", description=__doc__)
    p.add_argument("--root", help="data directory (default: $SERIESDUB_ROOT or /srv/seriesdub)")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name, func, help_, *positional):
        c = sub.add_parser(name, help=help_, description=help_)
        for arg in positional:
            optional = arg.endswith("?")
            c.add_argument(arg.rstrip("?"), **({"nargs": "?"} if optional else {}))
        c.set_defaults(func=func)
        return c

    add("init", cmd_init, "write commented config/global.toml and config/runtimes.toml")
    add("new-series", cmd_new_series, "create a series folder and its series.toml", "series")
    c = add("run", cmd_run, "bring episodes up to date", "series?", "episode?")
    c.add_argument("--watch", action="store_true", help="keep running and watch the inboxes")
    add("status", cmd_status, "show jobs, or the passes of one episode", "series?", "episode?")
    c = add("tracks", cmd_tracks, "list an episode's tracks", "series", "episode")
    c.add_argument("--json", action="store_true", help="print the whole manifest")
    c = add("track", cmd_track, "force what happens to a track", "series", "episode", "track")
    g = c.add_mutually_exclusive_group(required=True)
    for flag, action, help_ in (
        ("--use-base", "use-base", "translate from this track"),
        ("--resync-only", "resync-only", "repair and keep it, but never use it as a base"),
        ("--drop-track", "drop", "leave it out of the MKV"),
        ("--clear", "clear", "back to automatic"),
    ):
        g.add_argument(flag, dest="action", action="store_const", const=action, help=help_)
    c = add("exceptions", cmd_exceptions, "list or resolve exceptions")
    c.add_argument("--all", action="store_true", help="include resolved ones")
    c.add_argument("--json", action="store_true")
    c.add_argument("--resolve", type=int, metavar="ID")
    c = add("export", cmd_export, "write diagnostic pictures and tables", "series", "episode")
    c.add_argument(
        "what",
        choices=("frames", "sync", "speakers"),
        help="raw/mask/cleaned contact sheet, speech activity curves, or speaker similarity",
    )
    c.add_argument("--output", metavar="DIR", help="default: the episode's work/diagnostics")
    c.add_argument("--at", type=float, action="append", metavar="SECONDS", help="frame to show")
    for spec in passes.CHAIN:
        c = add(spec.name, cmd_pass, f"run only the {spec.name} pass", "series", "episode")
        c.add_argument("--force", action="store_true", help="run again although up to date")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.func(Root.locate(args.root), args)
    except (UsageError, ConfigError, ValidationError, AlreadyRunning, ValueError, OSError) as e:
        print(f"seriesdub-dbg: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
