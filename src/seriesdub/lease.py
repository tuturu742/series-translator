"""The single-GPU-stage lease: at most one heavy stage at a time per machine root."""

import fcntl
import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path


class LeaseTimeout(Exception):
    pass


class GpuLease:
    """An flock, so the kernel frees it when the holder dies and no stale lock can remain.

    The context value is the lock's descriptor. The worker process inherits it, which keeps
    the GPU leased while a worker is still running after its orchestrator was killed.
    """

    def __init__(self, path: Path):
        self.path = path

    def _open(self) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)

    @contextmanager
    def hold(
        self,
        owner: str,
        timeout_s: float,
        check_cancel: Callable[[], None] = lambda: None,
        poll_s: float = 0.5,
    ) -> Iterator[int]:
        fd = self._open()
        try:
            deadline = time.monotonic() + timeout_s
            while True:
                check_cancel()
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise LeaseTimeout(f"GPU still leased by {self.holder()}") from None
                    time.sleep(poll_s)
            info = {"owner": owner, "pid": os.getpid(), "since": time.time()}
            os.ftruncate(fd, 0)
            os.pwrite(fd, json.dumps(info).encode(), 0)
            yield fd
            os.ftruncate(fd, 0)
        finally:
            os.close(fd)

    def holder(self) -> dict | None:
        """Who holds the lease now, or None when it is free."""
        fd = self._open()
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                return None
            except BlockingIOError:
                try:
                    return json.loads(os.pread(fd, 4096, 0))
                except ValueError:
                    return {"owner": "unknown"}
        finally:
            os.close(fd)
