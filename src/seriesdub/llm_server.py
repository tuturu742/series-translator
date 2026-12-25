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


class ServerError(Exception):
    pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def command(server: LlmServer, name: str, port: int) -> list[str]:
    model = Path(server.model).expanduser().resolve()
    cmd = ["podman", "run", "-d", "--name", name, "--label", "seriesdub.managed=true"]
    cmd += ["--label", "seriesdub.worker=llm_server"]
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


@contextmanager
def running(server: LlmServer, check_cancel: Callable[[], None]) -> Iterator[str]:
    """Start the server, wait until it answers, and give its chat endpoint."""
    if not Path(server.model).expanduser().is_file():
        raise ServerError(f"no model file {server.model}")
    name = f"seriesdub-llm-{uuid.uuid4().hex[:8]}"
    port = _free_port()
    try:
        started = subprocess.run(command(server, name, port), capture_output=True, text=True)
        if started.returncode != 0:
            raise ServerError(f"cannot start the language model: {started.stderr.strip()[-500:]}")
        deadline = time.monotonic() + server.start_timeout_s
        while not _healthy(port):
            check_cancel()
            if not _alive(name):
                logs = subprocess.run(["podman", "logs", name], capture_output=True, text=True)
                raise ServerError(f"the language model stopped: {logs.stderr.strip()[-500:]}")
            if time.monotonic() > deadline:
                raise ServerError(f"the language model needed over {server.start_timeout_s:.0f} s")
            time.sleep(1)
        yield f"http://127.0.0.1:{port}/v1/chat/completions"
    finally:
        subprocess.run(["podman", "rm", "-f", "-t", "5", name], capture_output=True)


def _alive(name: str) -> bool:
    state = subprocess.run(
        ["podman", "inspect", "--format", "{{.State.Running}}", name],
        capture_output=True,
        text=True,
    )
    return state.stdout.strip() == "true"


def _healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return json.load(r).get("status") == "ok"
    except (urllib.error.URLError, OSError, ValueError):
        return False
