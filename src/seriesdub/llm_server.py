"""A llama.cpp server that lives only as long as the translation pass needs it."""

import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .config import LlmServer

# Bypass HTTP_PROXY/ALL_PROXY when polling loopback.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ServerError(Exception):
    pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def command(server: LlmServer, name: str, port: int, *, root: Path | None = None) -> list[str]:
    model = Path(server.model).expanduser().resolve()
    cmd = ["podman", "run", "-d", "--name", name, "--label", "seriesdub.managed=true"]
    cmd += ["--label", "seriesdub.worker=llm_server", "--label", "seriesdub.gpu=true"]
    if root is not None:
        cmd += ["--label", f"seriesdub.root={root.resolve()}"]
    cmd += ["--cap-drop", "all", "--security-opt", "no-new-privileges"]
    cmd += ["--security-opt", "label=disable", "-p", f"127.0.0.1:{port}:8080"]
    for device in server.devices:
        cmd += ["--device", device]
    if server.devices:
        cmd += ["--group-add", "keep-groups"]
    # The folder and not the file: a large model may be split into several files.
    cmd += ["-v", f"{model.parent}:/model:ro", server.image, "-m", f"/model/{model.name}"]
    cmd += ["--host", "0.0.0.0", "--port", "8080", "-ngl", "999", "-np", "1"]
    # Reasoning would multiply the time, and the prompt cache would only take memory.
    cmd += ["-c", str(server.context), "--jinja", "--reasoning-budget", "0", "--cache-ram", "0"]
    return [*cmd, *server.extra_args]


def _cleanup(name: str) -> None:
    try:
        subprocess.run(["podman", "rm", "-f", "-t", "5", name], capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pass


def _tail_logs(name: str) -> str:
    try:
        logs = subprocess.run(
            ["podman", "logs", "--tail", "40", name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=15,
        )
        return logs.stdout.strip()[-500:]
    except (OSError, subprocess.SubprocessError):
        return ""


@contextmanager
def running(
    server: LlmServer,
    check_cancel: Callable[[], None],
    log: Callable[[str], None] | None = None,
    *,
    root: Path | None = None,
) -> Iterator[str]:
    """Start the server, wait until it answers, and give its chat endpoint."""
    if not Path(server.model).expanduser().is_file():
        raise ServerError(f"no model file {server.model}")
    name = f"seriesdub-llm-{uuid.uuid4().hex[:8]}"
    port = _free_port()
    started_container = False
    try:
        if log:
            log(f"[llm_server] starting {Path(server.model).name} on 127.0.0.1:{port}")
        try:
            started = subprocess.run(
                command(server, name, port, root=root),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=server.start_timeout_s,
            )
        except FileNotFoundError as exc:
            raise ServerError("cannot find program 'podman'") from exc
        except subprocess.TimeoutExpired as exc:
            started_container = True
            raise ServerError(
                f"starting the language model exceeded {server.start_timeout_s:.0f} s"
            ) from exc
        started_container = True
        if started.returncode != 0:
            err = (started.stderr or started.stdout).strip()[-500:]
            raise ServerError(f"cannot start the language model: {err}")
        deadline = time.monotonic() + server.start_timeout_s
        while True:
            check_cancel()
            if _healthy(port):
                break
            if not _alive(name):
                raise ServerError(f"the language model stopped: {_tail_logs(name)}")
            if time.monotonic() > deadline:
                raise ServerError(f"the language model needed over {server.start_timeout_s:.0f} s")
            time.sleep(0.25)
        if log:
            log(f"[llm_server] ready on 127.0.0.1:{port}")
        yield f"http://127.0.0.1:{port}/v1/chat/completions"
    finally:
        if started_container:
            _cleanup(name)


def _alive(name: str) -> bool:
    try:
        state = subprocess.run(
            ["podman", "inspect", "--format", "{{.State.Running}}", name],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return state.returncode == 0 and state.stdout.strip() == "true"
    except (OSError, subprocess.SubprocessError):
        return False


def _healthy(port: int) -> bool:
    try:
        with _DIRECT.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return json.load(r).get("status") == "ok"
    except (urllib.error.URLError, OSError, ValueError):
        return False
