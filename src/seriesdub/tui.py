"""Live SeriesDub console. All terminal operations stay on the main thread."""

import argparse
import curses
import json
import os
import sqlite3
import subprocess
import textwrap
import threading
from contextlib import closing
from pathlib import Path


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def telemetry(drm=Path("/sys/class/drm"), meminfo=Path("/proc/meminfo")):
    fields = []
    try:
        mem = {
            line.split(":")[0]: int(line.split()[1]) for line in meminfo.read_text().splitlines()
        }
        total = mem["MemTotal"]
        fields.append(f"RAM {(total - mem['MemAvailable']) / 2**20:.1f}/{total / 2**20:.1f} GiB")
    except (OSError, KeyError, ValueError, IndexError):
        pass
    for device in sorted(drm.glob("card[0-9]*/device")):
        if not (device / "mem_info_vram_used").exists():
            continue
        for pattern, label, factor, unit in (
            ("mem_info_gtt_used", "GTT", 2**30, "GiB"),
            ("mem_info_vram_used", "VRAM", 2**30, "GiB"),
            ("gpu_busy_percent", "GPU", 1, "%"),
            ("hwmon/hwmon*/temp1_input", "GPU", 1000, "C"),
            ("hwmon/hwmon*/power1_average", "Power", 10**6, "W"),
        ):
            try:
                value = int(next(device.glob(pattern)).read_text())
                fields.append(f"{label} {value / factor:.1f}{unit}")
            except (OSError, StopIteration, ValueError):
                continue
        break
    return "   ".join(fields) or "Hardware counters unavailable"


def assets(episode):
    tracks = (read_json(episode / "manifest.json") or {}).get("tracks", [])
    state = read_json(episode / "state.json", {})
    overrides = read_json(episode / "overrides.json", {}).get("tracks", {})
    updates = {
        item["track_id"]: item
        for step in state.get("passes", {}).values()
        for item in step.get("result", {}).get("track_updates", [])
    }
    for track in tracks:
        update = updates.get(track["id"], {})
        track.update({k: v for k, v in update.items() if v is not None})
        override = overrides.get(track["id"])
        if override:
            track["disposition"] = {"use-base": "used-as-base", "drop": "dropped"}.get(
                override, override
            )
        kind = "embedded" if track.get("embedded") else "sidecar"
        yield (
            f"#{track.get('id')}  {track.get('kind', track.get('type'))}  "
            f"{track.get('language') or 'und'}  "
            f"{track.get('codec')}  {kind}  {track.get('disposition', 'kept-as-is')}  "
            f"{track.get('title') or ''}"
        )
        for key in ("sync", "offset_ms", "drift_ppm", "confidence", "replacement"):
            if key in track:
                yield f"    {key}  {track[key]}"
    if not tracks:
        yield "Waiting for inventory"


def continuity(kb):
    glossary = read_json(kb / "glossary.json", {})
    voices = read_json(kb / "voices/manifest.json", {})
    links = read_json(kb / "wiki/interwiki_map.json", {})
    for title, entries in (
        ("Pending terms", read_json(kb / "pending_terms.json", [])),
        ("Characters", voices.get("characters", {})),
        ("Interwiki", links),
        ("Glossary", glossary.get("terms", [])),
    ):
        yield f"{title}  {len(entries)}"
        if isinstance(entries, dict):
            entries = ({k: v} for k, v in entries.items())
        for entry in entries:
            yield "  " + json.dumps(entry, ensure_ascii=False)


def put(screen, y, text, style=0):
    height, width = screen.getmaxyx()
    if 0 <= y < height and width > 1:
        clean = "".join(c if c.isprintable() else " " for c in text)
        try:
            screen.addnstr(y, 0, clean.ljust(width), width - 1, style)
        except curses.error:
            pass  # resize or double-width glyph at right edge


def resolved_flags(root):
    path = root / "run/jobs.sqlite"
    if not path.is_file():
        return set()
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
            return set(
                db.execute(
                    "SELECT series, episode, pass, kind, message FROM exceptions WHERE resolved = 1"
                )
            )
    except sqlite3.Error:
        return set()


def console(screen, inbox):
    from .watch import discover

    try:
        curses.curs_set(0)
    except curses.error:
        pass
    from .runtime import STAGE_WORKERS

    screen.timeout(max(100, int(inbox.refresh * 1000)))
    notice = ""
    cursor = {}
    index = tab = scroll = 0
    tabs = ["Assets", "Passes", "Continuity", "Exceptions"]
    while True:
        height, width = screen.getmaxyx()
        screen.erase()
        mode = "PAUSED" if inbox.paused.is_set() else "WATCHING"
        put(screen, 0, f" SeriesDub   {mode}   {inbox.root}", curses.A_REVERSE)
        put(screen, 1, telemetry())
        sources = discover(inbox.root)
        index = min(index, max(0, len(sources) - 1))
        resolved = resolved_flags(inbox.root)
        rows = [snapshot(source, inbox, resolved) for source in sources]
        active = next((row for row in rows if row["stage"]), None)
        worker = STAGE_WORKERS.get(active["stage"], "") if active else ""
        put(screen, 2, notice or (f"Worker  {worker}   {active['label']}" if active else ""))
        alerts = [inbox.scan_error] if inbox.scan_error else []
        for row in rows:
            alerts.extend(f"{row['label']}  {msg}" for msg in row["alerts"])
        limit = max(1, min(len(rows), height // 3))
        start = max(0, index - limit + 1)
        put(
            screen,
            3,
            f" SERIES / EPISODE                 PROGRESS       STATUS   ({len(rows)} jobs)",
            curses.A_BOLD,
        )
        for pos in range(start, min(start + limit, len(rows))):
            row = rows[pos]
            put(
                screen,
                4 + pos - start,
                f" {row['label']:<32.32} {row['bar']}  {row['status']}",
                curses.A_REVERSE if pos == index else 0,
            )
        if not rows:
            put(screen, 4, " Drop .mkv or .mp4 files in series/<show>/inbox/")
        top = 5 + limit
        put(
            screen,
            top,
            "   ".join(f"[{title}]" if i == tab else title for i, title in enumerate(tabs))
            + f"    {len(alerts)} alerts",
            curses.A_BOLD,
        )
        details = []
        if tab == 3:
            details = alerts or ["No exceptions"]
        elif rows:
            row = rows[index]
            episode = row["episode"]
            if tab == 0:
                details = assets(episode)
            elif tab == 1:
                details = row["details"]
            else:
                details = continuity(episode.parent.parent / "kb")
        lines = [line for item in details for line in textwrap.wrap(item, max(1, width - 2))]
        room = max(0, height - top - 2)
        scroll = min(scroll, max(0, len(lines) - room))
        for i, line in enumerate(lines[scroll : scroll + room]):
            put(screen, top + 1 + i, " " + line)
        put(
            screen,
            height - 1,
            " j/k select  Tab pane  PgUp/Dn scroll  v next flag  p pause  q stop & quit",
            curses.A_REVERSE,
        )
        screen.refresh()
        key = screen.getch()
        if key in (ord("q"), 27):
            return
        if key != -1:
            notice = ""
        if key == ord("v") and rows:
            source = sources[index]
            times = rows[index]["times"]
            if times:
                pos = cursor.get(source, 0) % len(times)
                at = times[pos]
                cursor[source] = pos + 1
                episode = rows[index]["episode"]
                output = episode / "out" / f"{episode.name}.mkv"
                try:
                    player = subprocess.Popen(
                        [
                            "mpv",
                            "--no-terminal",
                            f"--start={at:.3f}",
                            "--",
                            output if output.exists() else source,
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    threading.Thread(target=player.wait, daemon=True).start()
                    notice = f"Flag {pos + 1}/{len(times)} at {at:.2f}s"
                except OSError as exc:
                    notice = str(exc)
            else:
                notice = "No timestamped flags on this episode"
        if key == ord("p"):
            if inbox.paused.is_set():
                inbox.paused.clear()
            else:
                inbox.paused.set()
        if key in (ord("j"), curses.KEY_DOWN, ord("k"), curses.KEY_UP):
            index = max(0, index + (1 if key in (ord("j"), curses.KEY_DOWN) else -1))
            scroll = 0
        if key in (9, curses.KEY_RIGHT, curses.KEY_LEFT):
            tab = (tab + (-1 if key == curses.KEY_LEFT else 1)) % len(tabs)
            scroll = 0
        if key in (curses.KEY_NPAGE, curses.KEY_PPAGE):
            scroll = max(0, scroll + (room if key == curses.KEY_NPAGE else -room))


def snapshot(source, inbox, resolved=frozenset()):
    from .inbox import episode_id, fallback_id

    series = inbox.root / "series" / source.relative_to(inbox.root / "series").parts[0]
    episode = series / "episodes" / (episode_id(source.stem) or fallback_id(source.stem))
    state = read_json(episode / "state.json") or {}
    passes = state.get("passes", {})
    manifest = read_json(episode / "manifest.json", {})
    plan = manifest.get("plan") or list(passes)
    error = inbox.errors.get(source)
    alerts = [error] if error else []
    status = "failed" if error else state.get("status", "pending")
    times = []
    stage = ""
    done = 0
    elapsed = 0
    details = [" > ".join(plan) or "Awaiting pass plan"]
    for name in plan:
        step = passes.get(name, {})
        phase = step.get("status", "pending")
        result = step.get("result") or {}
        report = step.get("report") or result.get("metrics") or {}
        for flag in result.get("flags", []):
            if (series.name, episode.name, name, flag["kind"], flag["message"]) in resolved:
                continue
            at = flag.get("at_s")
            if at is not None:
                times.append(at)
            stamp = "" if at is None else f" @ {at:.2f}s"
            alerts.append(f"{name}{stamp}  {flag['message']}")
        if phase in ("completed", "done", "skipped"):
            done += 1
            if step.get("started_at") and step.get("finished_at"):
                elapsed += step["finished_at"] - step["started_at"]
            else:
                elapsed += step.get("duration_s", 0)
        if phase in ("failed", "blocked", "unavailable") and status == "pending":
            status = f"{phase} {name}"
        if phase == "running":
            stage = name
            status = f"running {name}"
        if (
            step.get("error")
            and step["error"] != error
            and (series.name, episode.name, name, "pass_failed", step["error"]) not in resolved
        ):
            alerts.append(f"{name}  {step['error']}")
        if not result.get("flags"):
            alerts.extend(f"{name}  {msg}" for msg in report.get("warnings", []))
        details.append(f"{name}  {phase}  {json.dumps(report, ensure_ascii=False)}")
    if plan and done == len(plan) and not error:
        status = "completed"
    if inbox.active == source and done and elapsed and done < len(plan):
        status += f"  ETA ~{elapsed / done * (len(plan) - done):.0f}s"
    filled = 10 * done // max(1, len(plan))
    return dict(
        label=f"{series.name} / {source.stem}",
        episode=episode,
        bar="[" + "#" * filled + "-" * (10 - filled) + "]",
        status=status,
        details=details,
        alerts=alerts,
        times=sorted(set(times)),
        stage=stage,
    )


def main(argv=None):
    from .config import load_global
    from .watch import Inbox

    parser = argparse.ArgumentParser(description="Watch and process SeriesDub inboxes")
    parser.add_argument("--root", type=Path, default=os.getenv("SERIESDUB_ROOT", "/srv/seriesdub"))
    parser.add_argument("--settle", type=int, help="seconds of stable file size and mtime")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    settings = load_global(root / "config/global.toml")
    if args.settle is None:
        args.settle = settings.orchestrator.inbox_settle_s
    if args.settle < 0:
        parser.error("--settle must be nonnegative")
    inbox = Inbox(root, settle=args.settle)
    inbox.refresh = settings.tui.refresh_s
    inbox.interval = settings.orchestrator.scan_interval_s
    thread = threading.Thread(target=inbox.run, name="seriesdub-inbox")

    def start(screen):
        thread.start()
        console(screen, inbox)

    try:
        curses.wrapper(start)
    except KeyboardInterrupt:
        pass
    finally:
        inbox.cancel()
        if thread.is_alive():
            thread.join()


if __name__ == "__main__":
    main()
