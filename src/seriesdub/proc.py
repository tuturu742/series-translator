"""Run child processes with streamed output, cancellation and a timeout."""

import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Sequence


class Cancelled(Exception):
    """The run was asked to stop; the pass goes back to pending."""


class ProcessTimeout(Exception):
    pass


def _kill_group(proc: subprocess.Popen, grace_s: float = 5.0) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(grace_s)
            break
        except subprocess.TimeoutExpired:
            continue
    proc.wait()


def run_streaming(
    cmd: Sequence[str],
    on_line: Callable[[str, str], None],
    check_cancel: Callable[[], None] = lambda: None,
    timeout_s: float | None = None,
    pass_fds: Sequence[int] = (),
    env: dict[str, str] | None = None,
) -> int:
    """Run `cmd`, calling on_line("out" | "err", line) here, in the calling thread."""
    proc = subprocess.Popen(
        list(cmd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,  # so that grandchildren can be stopped too
        pass_fds=tuple(pass_fds),
        env=env,
    )
    lines: queue.Queue[tuple[str, str]] = queue.Queue()

    def read(name: str, stream) -> None:
        with stream:
            for line in stream:
                lines.put((name, line.rstrip("\r\n")))

    readers = [
        threading.Thread(target=read, args=("out", proc.stdout), daemon=True),
        threading.Thread(target=read, args=("err", proc.stderr), daemon=True),
    ]
    for t in readers:
        t.start()
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    try:
        while proc.poll() is None or any(t.is_alive() for t in readers) or not lines.empty():
            check_cancel()
            if deadline is not None and time.monotonic() > deadline:
                raise ProcessTimeout(f"{cmd[0]} exceeded {timeout_s:.0f} s")
            try:
                on_line(*lines.get(timeout=0.2))
            except queue.Empty:
                continue
    except BaseException:
        _kill_group(proc)
        raise
    return proc.returncode
