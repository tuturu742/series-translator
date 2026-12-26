"""Run the enabled passes of every episode, checkpointing each one in state.json."""

import fcntl
import os
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

from pydantic import ValidationError

from . import inbox, passes, runtime
from .config import ConfigError, SeriesConfig, load_global, load_runtimes, load_series
from .db import JobDB
from .inbox import EpisodeInputs
from .lease import GpuLease, LeaseTimeout
from .models import (
    EpisodeState,
    Flag,
    Manifest,
    Overrides,
    PassResult,
    PassState,
    PassStatus,
)
from .passes import PassContext, PassError, PassSpec
from .paths import EpisodePaths, Root, SeriesPaths
from .proc import Cancelled
from .util import fingerprint_file, hash_json


class AlreadyRunning(Exception):
    pass


def output_hash(episode: EpisodePaths, result: PassResult) -> str | None:
    """Hash of a result and the files it names; None when a file is missing."""
    names = {
        *result.outputs.values(),
        *(t.path for t in result.tracks),
        *(u.path for u in result.track_updates if u.path),
    }
    try:
        files = {n: fingerprint_file(episode.dir / n) for n in sorted(names)}
    except OSError:
        return None
    # Flags are messages for people; rewording one must not repeat later passes.
    return hash_json([result.model_dump(mode="json", exclude={"flags"}), files])


def enabled(config: SeriesConfig, spec: PassSpec) -> bool:
    return spec.toggle is None or getattr(config.passes, spec.toggle)


class Orchestrator:
    """Usable from a thread: create it there, and call `stop()` from anywhere."""

    def __init__(self, root: Root):
        self.root = root
        self.config = load_global(root.global_config)
        self.runtimes = load_runtimes(root.runtimes)
        self.db = JobDB(root.db)
        self.lease = GpuLease(root.run / "gpu.lock")
        self._stop = threading.Event()
        self._seen: dict[tuple[str, str], str] = {}

    def stop(self) -> None:
        self._stop.set()

    def check_cancel(self) -> None:
        if self._stop.is_set():
            raise Cancelled

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Only one orchestrator may write episode state under a root."""
        self.root.run.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.root.run / "orchestrator.lock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise AlreadyRunning(f"another run is active under {self.root.dir}") from None
            yield
        finally:
            os.close(fd)

    # --- scheduling -------------------------------------------------------------------------

    def run_forever(self) -> None:
        with self.exclusive():
            while not self._stop.is_set():
                self._scan_and_run(only_changed=True)
                self._stop.wait(self.config.orchestrator.scan_interval_s)

    def run_once(self, series: str | None = None, episode: str | None = None) -> dict[str, str]:
        """Bring everything (or one series, or one episode) up to date. Returns job statuses."""
        with self.exclusive():
            return self._scan_and_run(series, episode)

    def _scan_and_run(
        self, only: str | None = None, only_episode: str | None = None, only_changed: bool = False
    ) -> dict[str, str]:
        todo: list[tuple[SeriesPaths, EpisodeInputs]] = []
        for series in self.root.all_series():
            if only and series.slug != only:
                continue
            found = inbox.scan(series.inbox, self.config.orchestrator.inbox_settle_s)
            for inputs in found.episodes.values():
                if only_episode and inputs.episode_id != only_episode:
                    continue
                key = (series.slug, inputs.episode_id)
                if only_changed and self._seen.get(key) == self._signature(series, inputs):
                    continue
                self.db.set_job(*key, "pending")
                todo.append((series, inputs))
        statuses = {}
        for series, inputs in todo:
            if self._stop.is_set():
                break
            signature = self._signature(series, inputs)
            status = self.run_episode(series, inputs)
            statuses[f"{series.slug}/{inputs.episode_id}"] = status
            if status != "pending":
                self._seen[series.slug, inputs.episode_id] = signature
        return statuses

    def _signature(self, series: SeriesPaths, inputs: EpisodeInputs) -> str:
        """Cheap change detection between scans; the real decision is each pass's input hash."""
        watched = [
            *inputs.files(),
            *inputs.duplicates,
            series.config,
            series.episode(inputs.episode_id).overrides,
        ]
        stamps = []
        for f in watched:
            try:
                st = f.stat()
                stamps.append([str(f), st.st_size, st.st_mtime_ns])
            except OSError:
                stamps.append([str(f), None])
        return hash_json(stamps)

    # --- one episode ------------------------------------------------------------------------

    def run_episode(
        self,
        series: SeriesPaths,
        inputs: EpisodeInputs,
        only: str | None = None,
        force: bool = False,
    ) -> str:
        """Run the chain, or just the pass `only` (after inventory). Returns the job status.

        With `force`, `only` runs again even if nothing it depends on changed.
        """
        return _EpisodeRun(self, series, inputs).run(only, force)


class _EpisodeRun:
    def __init__(self, orch: Orchestrator, series: SeriesPaths, inputs: EpisodeInputs):
        self.o = orch
        self.series = series
        self.inputs = inputs
        self.ep = series.episode(inputs.episode_id)
        self.key = (series.slug, self.ep.id)
        self.state = EpisodeState()

    def log(self, pass_name: str, message: str) -> None:
        self.series.logs.mkdir(parents=True, exist_ok=True)
        with (self.series.logs / f"{self.ep.id}.log").open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {pass_name}: {message}\n")

    def event(self, pass_name: str, message: str) -> None:
        self.o.db.add_event(*self.key, pass_name, message)
        self.log(pass_name, message)

    def run(self, only: str | None, force: bool) -> str:
        db = self.o.db
        try:
            self.config = load_series(
                self.series.config, self.o.config.defaults, self.inputs.override
            )
            self.overrides = (
                Overrides.load(self.ep.overrides) if self.ep.overrides.exists() else Overrides()
            )
        except (ConfigError, ValidationError) as e:
            db.replace_flags(
                *self.key, "config", [Flag(kind="config", message=str(e), severity="error")]
            )
            db.set_job(*self.key, "failed", message=str(e))
            return "failed"
        db.replace_flags(*self.key, "config", [])
        if self.ep.state.exists():
            try:
                self.state = EpisodeState.load(self.ep.state)
            except ValidationError as e:  # from another version; the passes simply run again
                self.event("state", f"ignoring unreadable state.json: {e}")

        plan = [s for s in passes.CHAIN if enabled(self.config, s)]
        try:
            for spec in passes.CHAIN:
                if spec not in plan:
                    if self.state.passes.pop(spec.name, None):
                        self.save()
                    db.replace_flags(*self.key, spec.name, [])
                elif only is None or spec.name in ("inventory", only):
                    self.o.check_cancel()
                    self.run_pass(spec, force and spec.name == only)
                    if spec.name == "inventory" and self.done("inventory"):
                        manifest = Manifest.load(self.ep.manifest)
                        manifest.plan = [s.name for s in plan]
                        manifest.save(self.ep.manifest)
        except Cancelled:
            db.set_job(*self.key, "pending", message="stopped")
            return "pending"
        status = self.overall(plan)
        db.set_job(*self.key, status, progress=1.0)
        return status

    def overall(self, plan: list[PassSpec]) -> str:
        states = {s.name: self.state.passes.get(s.name, PassState()) for s in plan}
        if any(states[n].status is PassStatus.FAILED for n in ("inventory", "mux") if n in states):
            return "failed"
        # Whatever did not finish has raised an exception, which a person may have resolved.
        return "attention" if self.o.db.needs_attention(*self.key) else "done"

    def save(self) -> None:
        self.state.save(self.ep.state)

    def done(self, name: str) -> bool:
        state = self.state.passes.get(name)
        return state is not None and state.status is PassStatus.DONE

    def finish(self, spec: PassSpec, state: PassState, flags: list[Flag]) -> None:
        self.state.passes[spec.name] = state
        self.save()
        self.o.db.replace_flags(*self.key, spec.name, flags)

    def input_hash(self, spec: PassSpec, version: int) -> str:
        config = self.config.model_dump(mode="json", include=set(spec.config))
        upstream = {
            n: self.state.passes[n].output_hash for n in (*spec.needs, *spec.uses) if self.done(n)
        }
        if spec.source_only:
            upstream["inventory"] = self.state.passes["inventory"].result.metrics["source"]
        overrides = self.overrides.model_dump() if spec.overrides else None
        toggles = {t: getattr(self.config.passes, t) for t in spec.toggles}
        return hash_json([version, config, upstream, overrides, toggles])

    def run_pass(self, spec: PassSpec, force: bool) -> None:
        module = passes.load(spec.name)
        if module is None:
            msg = f"the {spec.name} pass is enabled but not implemented in this version"
            state = PassState(status=PassStatus.UNAVAILABLE, error=msg)
            self.finish(spec, state, [Flag(kind="pass_unavailable", message=msg)])
            return
        waiting = [n for n in spec.needs if not self.done(n)]
        if waiting:
            msg = f"needs {', '.join(waiting)}, which did not finish"
            state = PassState(status=PassStatus.BLOCKED, error=msg)
            # A failed pass has its own exception; only a pass that is switched off needs saying.
            off = [n for n in waiting if n not in self.state.passes]
            severity = "warning" if off else "info"
            self.finish(spec, state, [Flag(kind="pass_blocked", message=msg, severity=severity)])
            return

        wanted = self.input_hash(spec, module.VERSION)
        old = self.state.passes.get(spec.name)
        if (
            spec.name != "inventory"  # always runs: it is quick and notices changed files
            and not force
            and old is not None
            and old.status is PassStatus.DONE
            and old.input_hash == wanted
            and output_hash(self.ep, old.result) == old.output_hash
        ):
            self.o.db.replace_flags(*self.key, spec.name, old.result.flags)
            return
        self.attempt(spec, module, wanted)

    def attempt(self, spec: PassSpec, module, wanted: str) -> None:
        opts = self.o.config.orchestrator
        state = PassState(status=PassStatus.RUNNING, input_hash=wanted, started_at=time.time())
        self.state.passes[spec.name] = state
        self.save()
        self.event(spec.name, "started")
        while True:
            state.attempts += 1
            try:
                self.o.db.set_job(*self.key, "running", spec.name)
                state.result = self.execute(spec, module)
                digest = output_hash(self.ep, state.result)
                if digest is None:
                    raise PassError("the pass reported an output file that does not exist")
                state.output_hash = digest
                state.status = PassStatus.DONE
                break
            except Cancelled:
                state.status = PassStatus.PENDING
                self.save()
                self.event(spec.name, "stopped")
                raise
            except Exception as e:
                if isinstance(e, PassError | LeaseTimeout):
                    state.error = str(e)
                else:
                    state.error = f"{type(e).__name__}: {e}"
                    self.log(spec.name, traceback.format_exc())
                retry = isinstance(e, PassError) and e.retryable
                if not retry or state.attempts > opts.max_retries:
                    state.status = PassStatus.FAILED
                    break
                self.event(spec.name, f"attempt {state.attempts} failed, retrying: {e}")
                self.o._stop.wait(opts.retry_delay_s)
        state.finished_at = time.time()
        if state.status is PassStatus.DONE:
            state.error = ""
            self.event(spec.name, f"done in {state.finished_at - state.started_at:.1f} s")
            self.finish(spec, state, state.result.flags)
        else:
            self.event(spec.name, f"failed: {state.error}")
            flag = Flag(kind="pass_failed", message=state.error, severity="error")
            self.finish(spec, state, [flag])

    def execute(self, spec: PassSpec, module) -> PassResult:
        last = 0.0

        def progress(fraction: float, message: str = "") -> None:
            nonlocal last
            now = time.monotonic()
            if now - last >= 0.5:  # ffmpeg and models report far more often than anyone reads
                last = now
                self.o.db.set_job(*self.key, "running", spec.name, fraction, message)

        ctx = PassContext(
            spec=spec,
            series=self.series,
            episode=self.ep,
            inputs=self.inputs,
            config=self.config,
            global_config=self.o.config,
            runtimes=self.o.runtimes,
            overrides=self.overrides,
            results={
                n: self.state.passes[n].result for n in (*spec.needs, *spec.uses) if self.done(n)
            },
            log=lambda message: self.log(spec.name, message),
            progress=progress,
            check_cancel=self.o.check_cancel,
        )
        self.o.check_cancel()
        lease = (
            self.o.lease.hold(
                f"{self.key[0]}/{self.key[1]} {spec.name}",
                self.o.config.hardware.gpu_lease_timeout_s,
                self.o.check_cancel,
            )
            if spec.gpu
            else nullcontext()
        )
        with lease as fd:
            ctx.lease_fd = fd
            if spec.gpu:
                runtime.sweep_stale_gpu_containers(self.o.root.dir, log=ctx.log)
            return module.run(ctx)


def find_inputs(series: SeriesPaths, episode: str) -> EpisodeInputs | None:
    return inbox.scan(series.inbox).episodes.get(episode)


def init_series(root: Root, slug: str, template: str) -> Path:
    series = root.series(slug)
    if series.config.exists():
        raise FileExistsError(series.config)
    series.create()
    series.config.write_text(template, encoding="utf-8")
    return series.config
