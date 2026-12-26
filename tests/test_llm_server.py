import io
import json
import subprocess
from unittest import mock

import pytest

from seriesdub import llm_server
from seriesdub.config import LlmServer
from seriesdub.proc import Cancelled


def test_only_this_machine_can_reach_it_and_the_model_is_read_only(tmp_path):
    cmd = llm_server.command(
        LlmServer(model=str(tmp_path / "m.gguf")), "n", 1234, root=tmp_path / "root"
    )
    assert "127.0.0.1:1234:8080" in cmd
    assert f"{tmp_path}:/model:ro" in cmd
    assert cmd[cmd.index("-m") + 1] == "/model/m.gguf"
    assert "seriesdub.gpu=true" in cmd
    assert f"seriesdub.root={(tmp_path / 'root').resolve()}" in cmd


def test_a_missing_model_is_reported_by_name(tmp_path):
    server = LlmServer(model=str(tmp_path / "gone.gguf"))
    with pytest.raises(llm_server.ServerError, match=r"gone\.gguf"):
        with llm_server.running(server, lambda: None):
            pass


def test_running_waits_for_health_and_cleans_up(tmp_path, monkeypatch):
    model = tmp_path / "demo.gguf"
    model.write_bytes(b"gguf")
    calls = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        if cmd[:2] == ["podman", "run"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="cid\n", stderr="")
        if cmd[:2] == ["podman", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="true\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    health_seq = iter([False, True])
    monkeypatch.setattr(llm_server.subprocess, "run", fake_run)
    monkeypatch.setattr(llm_server, "_healthy", lambda _port: next(health_seq))
    monkeypatch.setattr(llm_server.time, "sleep", lambda _s: None)

    logs = []
    with llm_server.running(LlmServer(model=str(model)), lambda: None, log=logs.append) as ep:
        assert ep.startswith("http://127.0.0.1:")
        assert ep.endswith("/v1/chat/completions")

    assert any(c[:4] == ["podman", "rm", "-f", "-t"] for c in calls)
    assert any("ready" in line for line in logs)


def test_running_captures_stdout_crash_logs_and_cleans_up(tmp_path, monkeypatch):
    model = tmp_path / "demo.gguf"
    model.write_bytes(b"gguf")
    rm_seen = []

    def fake_run(cmd, **_kwargs):
        if cmd[:2] == ["podman", "run"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="cid\n", stderr="")
        if cmd[:2] == ["podman", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="false\n", stderr="")
        if cmd[:2] == ["podman", "logs"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="fatal: bad flag on stdout\n")
        if cmd[:2] == ["podman", "rm"]:
            rm_seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(llm_server.subprocess, "run", fake_run)
    monkeypatch.setattr(llm_server, "_healthy", lambda _port: False)

    with pytest.raises(llm_server.ServerError, match="bad flag on stdout"):
        with llm_server.running(LlmServer(model=str(model)), lambda: None):
            pass
    assert len(rm_seen) == 1


def test_running_missing_podman_reports_clean_server_error(tmp_path, monkeypatch):
    model = tmp_path / "demo.gguf"
    model.write_bytes(b"gguf")
    monkeypatch.setattr(
        llm_server.subprocess, "run", mock.Mock(side_effect=FileNotFoundError("podman"))
    )
    with pytest.raises(llm_server.ServerError, match="cannot find program 'podman'"):
        with llm_server.running(LlmServer(model=str(model)), lambda: None):
            pass


def test_running_cancel_during_startup_cleans_up_container(tmp_path, monkeypatch):
    model = tmp_path / "demo.gguf"
    model.write_bytes(b"gguf")
    rm_seen = []

    def fake_run(cmd, **_kwargs):
        if cmd[:2] == ["podman", "run"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="cid\n", stderr="")
        if cmd[:2] == ["podman", "rm"]:
            rm_seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="true\n", stderr="")

    def cancel():
        raise Cancelled("stop")

    monkeypatch.setattr(llm_server.subprocess, "run", fake_run)
    with pytest.raises(Cancelled):
        with llm_server.running(LlmServer(model=str(model)), cancel):
            pass
    assert len(rm_seen) == 1


def test_healthy_uses_direct_no_proxy_opener(monkeypatch):
    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    opened = []

    def fake_open(url, timeout):
        opened.append((url, timeout))
        return _Resp(json.dumps({"status": "ok"}).encode())

    monkeypatch.setattr(llm_server._DIRECT, "open", fake_open)
    assert llm_server._healthy(4321) is True
    assert opened == [("http://127.0.0.1:4321/health", 2)]
