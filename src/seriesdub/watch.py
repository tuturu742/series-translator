"""Poll a series library and submit stable inputs once per observed revision."""

import threading
import time
from pathlib import Path

from .inbox import scan
from .paths import Root


def entries(root):
    for series in Root(root).all_series():
        for inputs in scan(series.inbox).episodes.values():
            yield inputs.source, (series, inputs)


def discover(root):
    return [source for source, _ in entries(root)]


def submit_episode(root, source, watcher=None):
    from .orchestrator import Orchestrator

    series, inputs = dict(entries(root))[source]
    runner = Orchestrator(Root(root))
    try:
        if watcher is not None:
            watcher.runner = runner
            if watcher.stop.is_set():
                return
        with runner.exclusive():
            if runner.run_episode(series, inputs) == "failed":
                jobs = runner.db.jobs(series.slug)
                job = next(row for row in jobs if row["episode"] == inputs.episode_id)
                raise RuntimeError(job["message"] or "Episode failed, see pass details")
    finally:
        if watcher is not None:
            watcher.runner = None
        runner.db.close()


def signature(root, series, inputs):
    paths = [
        *inputs.files(),
        *inputs.duplicates,
        series.config,
        series.episode(inputs.episode_id).overrides,
        root / "config/global.toml",
        root / "config/runtimes.toml",
    ]
    result = []
    for path in paths:
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        result.append((path, stat.st_size, stat.st_mtime_ns, stat.st_ino))
    return tuple(result)


class Inbox:
    def __init__(self, root: Path, submit=None, settle=5):
        self.root = root
        self.refresh = 0.5
        self.interval = 1
        self.runner = None
        self.submit = submit or (lambda source: submit_episode(root, source, self))
        self.settle = settle
        self.seen = {}
        self.submitted = {}
        self.errors = {}
        self.active = None
        self.stop = threading.Event()
        self.paused = threading.Event()
        self.scan_error = ""

    def cancel(self):
        self.stop.set()
        runner = self.runner
        if runner is not None:
            runner.stop()

    def poll(self):
        sources = dict(entries(self.root))
        for missing in self.seen.keys() - set(sources):
            self.seen.pop(missing)
            self.submitted.pop(missing, None)
            self.errors.pop(missing, None)
        for source in sources:
            if self.stop.is_set() or self.paused.is_set():
                break
            try:
                revision = signature(self.root, *sources[source])
                previous, since = self.seen.get(source, (None, 0))
                now = time.monotonic()
                if previous != revision:
                    self.seen[source] = (revision, now)
                    self.errors.pop(source, None)
                    since = now
                if now - since < self.settle or self.submitted.get(source) == revision:
                    continue
                self.submitted[source] = revision
                self.active = source
                self.submit(source)
                self.errors.pop(source, None)
            except Exception as exc:
                self.errors[source] = str(exc) or type(exc).__name__
            finally:
                self.active = None

    def run(self):
        while not self.stop.is_set():
            try:
                self.poll()
                self.scan_error = ""
            except OSError as exc:
                self.scan_error = str(exc)
            self.stop.wait(self.interval)
