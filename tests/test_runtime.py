"""Unit tests for seriesdub.runtime and seriesdub.entrypoint."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from seriesdub import entrypoint, runtime
from seriesdub.proc import Cancelled, ProcessTimeout

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRuntimeConfig(unittest.TestCase):
    def test_load_repo_runtimes_toml(self) -> None:
        cfg = runtime.load_runtimes(REPO_ROOT / "config" / "runtimes.toml")
        self.assertEqual(cfg.gpu_arch, "gfx1151")
        self.assertEqual(cfg.unified_memory_gb, 128)
        self.assertTrue(cfg.fallback_to_local)

        expected_workers = {
            "media_worker",
            "sub_sync_worker",
            "video_clean_worker",
            "asr_diarize_worker",
            "wiki_worker",
            "llm_worker",
            "tts_worker",
            "mux_worker",
        }
        self.assertTrue(expected_workers.issubset(cfg.workers.keys()))

        for worker in cfg.workers.values():
            cfile = REPO_ROOT / worker.containerfile
            self.assertTrue(cfile.is_file(), f"Missing Containerfile: {cfile}")

        for stage in ("separate", "asr", "diarize"):
            spec = cfg.worker_for_stage(stage)
            self.assertEqual(spec.name, "asr_diarize_worker")
            self.assertTrue(spec.gpu)
            self.assertEqual(spec.backend, "rocm")
            self.assertIn("/dev/kfd", spec.devices)
            self.assertIn("/dev/dri", spec.devices)
            self.assertEqual(spec.env["HSA_OVERRIDE_GFX_VERSION"], "11.5.1")

        llm = cfg.worker_for_stage("translate")
        self.assertEqual(llm.name, "llm_worker")
        self.assertEqual(llm.backend, "vulkan")
        self.assertEqual(llm.network, "host")
        self.assertEqual(llm.memory_limit_gb, 96)

        mux = cfg.worker_for_stage("mux")
        self.assertFalse(mux.gpu)
        self.assertEqual(mux.network, "none")

    def test_load_missing_config_uses_defaults(self) -> None:
        cfg = runtime.load_runtimes(Path("/nonexistent/runtimes.toml"))
        self.assertEqual(cfg.worker_for_stage("tts").name, "tts_worker")
        self.assertEqual(cfg.worker_for_stage("inventory").name, "media_worker")
        with self.assertRaises(ValueError):
            cfg.worker_for_stage("unknown_stage")


class TestCommandBuildersAndMounts(unittest.TestCase):
    def test_build_run_command_podman_rocm(self) -> None:
        cfg = runtime.load_runtimes(REPO_ROOT / "config" / "runtimes.toml")
        worker = cfg.worker_for_stage("tts")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "show"
            ep = series / "episodes" / "S01E01"
            ep.mkdir(parents=True)
            cmd = runtime.build_run_command(
                worker,
                ["--stage", "tts"],
                mounts=[
                    (series, str(series), "rw"),
                    (ep, str(ep), "rw"),  # redundant child of series rw
                    (REPO_ROOT, "/app", "ro"),
                ],
                engine="podman",
                container_name="seriesdub-tts-test",
                labels={"seriesdub.stage": "tts"},
            )
            self.assertEqual(cmd[:3], ["podman", "run", "--rm"])
            self.assertIn("--device", cmd)
            self.assertIn("/dev/kfd:/dev/kfd", cmd)
            self.assertIn("/dev/dri:/dev/dri", cmd)
            self.assertIn("--group-add=keep-groups", cmd)
            self.assertIn("--security-opt=seccomp=unconfined", cmd)
            self.assertIn("--memory", cmd)
            self.assertIn("48g", cmd)
            self.assertIn("--shm-size", cmd)
            self.assertIn("seriesdub.stage=tts", cmd)
            vol_args = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-v"]
            self.assertIn(f"{series.resolve()}:{series.resolve()}:rw", vol_args)
            self.assertIn(f"{REPO_ROOT.resolve()}:/app:ro", vol_args)
            self.assertNotIn(f"{ep.resolve()}:{ep.resolve()}:rw", vol_args)

    def test_build_run_command_docker_translates_keep_groups(self) -> None:
        cfg = runtime.load_runtimes(REPO_ROOT / "config" / "runtimes.toml")
        worker = cfg.worker_for_stage("asr")
        cmd = runtime.build_run_command(worker, ["--stage", "asr"], engine="docker")
        self.assertNotIn("--group-add=keep-groups", cmd)
        self.assertIn("--group-add=video", cmd)
        self.assertIn("--group-add=render", cmd)

    def test_build_image_command(self) -> None:
        cfg = runtime.load_runtimes(REPO_ROOT / "config" / "runtimes.toml")
        worker = cfg.worker_for_stage("mux")
        cmd = runtime.build_image_command(worker, REPO_ROOT, engine="podman")
        self.assertEqual(
            cmd,
            [
                "podman",
                "build",
                "-t",
                worker.image,
                "-f",
                str((REPO_ROOT / worker.containerfile).resolve()),
                str(REPO_ROOT.resolve()),
            ],
        )

    def test_collect_input_mounts_covers_symlinked_source_and_sidecar_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "series" / "show"
            inbox = series / "inbox"
            ep = series / "episodes" / "S01E01"
            lib_video = root / "nas_video"
            lib_subs = root / "nas_subs"
            for d in (inbox, ep, lib_video, lib_subs):
                d.mkdir(parents=True)

            real_mkv = lib_video / "S01E01.mkv"
            real_mkv.write_bytes(b"mkv")
            real_srt = lib_subs / "S01E01.ru.srt"
            real_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")

            link_mkv = inbox / "S01E01.mkv"
            link_srt = inbox / "S01E01.ru.srt"
            link_mkv.symlink_to(real_mkv)
            link_srt.symlink_to(real_srt)

            mounts = runtime.collect_input_mounts(series, link_mkv, ep, {})
            targets = {m[1]: m[2] for m in mounts}
            self.assertEqual(targets[str(series.resolve())], "rw")
            self.assertEqual(targets[str(real_mkv.resolve())], "ro")
            self.assertEqual(targets[str(real_srt.resolve())], "ro")


class TestExecutionAndInspection(unittest.TestCase):
    def test_detect_engine_prefers_podman(self) -> None:
        def fake_which(name: str) -> str | None:
            return f"/usr/bin/{name}" if name in ("podman", "docker") else None

        with mock.patch("shutil.which", side_effect=fake_which):
            self.assertEqual(runtime.detect_engine("auto"), "podman")
            self.assertEqual(runtime.detect_engine("docker"), "docker")
            self.assertEqual(runtime.detect_engine("local"), "local")
        with mock.patch("shutil.which", return_value=None):
            self.assertEqual(runtime.detect_engine("auto"), "local")
            self.assertEqual(runtime.detect_engine("podman"), "local")

    def test_list_active_workers_parses_podman_json(self) -> None:
        sample = json.dumps(
            [
                {
                    "Id": "abcdef1234567890",
                    "Names": ["seriesdub-asr-001"],
                    "Image": "localhost/seriesdub-asr-diarize-worker:latest",
                    "Status": "Up 12 seconds",
                    "Labels": {
                        "seriesdub.managed": "true",
                        "seriesdub.worker": "asr_diarize_worker",
                        "seriesdub.stage": "asr",
                        "seriesdub.episode": "S01E01",
                    },
                }
            ]
        )
        completed = subprocess.CompletedProcess(["podman", "ps"], 0, stdout=sample, stderr="")
        with (
            mock.patch("seriesdub.runtime.detect_engine", return_value="podman"),
            mock.patch("subprocess.run", return_value=completed),
        ):
            active = runtime.list_active_workers()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["worker"], "asr_diarize_worker")
        self.assertEqual(active[0]["stage"], "asr")
        self.assertEqual(active[0]["episode"], "S01E01")

    def test_run_stage_local_subprocess_uses_entrypoint_and_streams(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "series"
            source = series / "inbox" / "S01E01.mkv"
            episode = series / "episodes" / "S01E01"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"")

            seen_progress: list[tuple[float, str]] = []
            seen_logs: list[str] = []

            def fake_stream(cmd, on_line, check_cancel, timeout_s, pass_fds, env):
                self.assertEqual(cmd[:3], [sys.executable, "-m", "seriesdub.entrypoint"])
                self.assertEqual(pass_fds, (9,))
                on_line("out", json.dumps({"progress": 0.5, "message": "halfway"}))
                on_line("err", "working...")
                out_idx = cmd.index("--output") + 1
                Path(cmd[out_idx]).write_text(json.dumps({"ok": True}), encoding="utf-8")
                return 0

            with mock.patch("seriesdub.runtime.run_streaming", side_effect=fake_stream):
                res = runtime.run_stage_in_worker(
                    "inventory",
                    series,
                    source,
                    episode,
                    {"source_lang": "en", "target_langs": ["ru"], "plan": ["inventory"]},
                    mode="local",
                    lease_fd=9,
                    progress=lambda frac, msg: seen_progress.append((frac, msg)),
                    log=seen_logs.append,
                )
            self.assertEqual(res, {"ok": True})
            self.assertEqual(seen_progress, [(0.5, "halfway")])
            self.assertTrue(any("working..." in line for line in seen_logs))

    def test_run_stage_missing_image_named_in_fallback_error(self) -> None:
        cfg = runtime.load_runtimes(REPO_ROOT / "config" / "runtimes.toml")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "series"
            source = series / "inbox" / "S01E01.mkv"
            episode = series / "episodes" / "S01E01"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"")

            def fake_fail(cmd, on_line, **kwargs):
                on_line("err", "whisperx not found")
                return 1

            with (
                mock.patch("seriesdub.runtime.detect_engine", return_value="podman"),
                mock.patch("seriesdub.runtime.image_exists", return_value=False),
                mock.patch("seriesdub.runtime.run_streaming", side_effect=fake_fail),
            ):
                with self.assertRaises(runtime.WorkerExecutionError) as ctx:
                    runtime.run_stage_in_worker("asr", series, source, episode, {}, runtimes=cfg)
            self.assertIn("localhost/seriesdub-asr-diarize-worker:latest", str(ctx.exception))
            self.assertFalse(ctx.exception.retryable)

    def test_run_stage_exit_75_sets_retryable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "series"
            source = series / "inbox" / "S01E01.mkv"
            episode = series / "episodes" / "S01E01"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"")

            with mock.patch("seriesdub.runtime.run_streaming", return_value=runtime.EXIT_RETRY):
                with self.assertRaises(runtime.WorkerExecutionError) as ctx:
                    runtime.run_stage_in_worker(
                        "translate", series, source, episode, {}, mode="local"
                    )
            self.assertTrue(ctx.exception.retryable)

    def test_run_stage_kind_command_executes_configured_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "series"
            source = series / "inbox" / "S01E01.mkv"
            episode = series / "episodes" / "S01E01"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"")

            script = root / "fake_worker.py"
            script.write_text(
                "import json, sys\n"
                "from pathlib import Path\n"
                "req = json.loads(Path(sys.argv[1]).read_text())\n"
                "print(json.dumps({'progress': 0.75, 'message': 'cmd-step'}), flush=True)\n"
                "out = json.dumps({'via': 'command', 'stage': req['stage']})\n"
                "Path(req['result_path']).write_text(out)\n",
                encoding="utf-8",
            )
            cfg = runtime.load_runtimes(REPO_ROOT / "config" / "runtimes.toml")
            cfg.workers["wiki_worker"].kind = "command"
            cfg.workers["wiki_worker"].command = [sys.executable, str(script)]

            prog: list[tuple[float, str]] = []
            res = runtime.run_stage_in_worker(
                "wiki_index",
                series,
                source,
                episode,
                {"source_lang": "en"},
                runtimes=cfg,
                progress=lambda f, m: prog.append((f, m)),
            )
            self.assertEqual(res, {"via": "command", "stage": "wiki_index"})
            self.assertEqual(prog, [(0.75, "cmd-step")])

    def test_run_stage_container_abort_cleans_up_container(self) -> None:
        cfg = runtime.load_runtimes(REPO_ROOT / "config" / "runtimes.toml")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "series"
            source = series / "inbox" / "S01E01.mkv"
            episode = series / "episodes" / "S01E01"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"")

            rm_calls: list[list[str]] = []

            def fake_rm(cmd, **kwargs):
                rm_calls.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch("seriesdub.runtime.detect_engine", return_value="podman"),
                mock.patch("seriesdub.runtime.image_exists", return_value=True),
                mock.patch("seriesdub.runtime.run_streaming", side_effect=Cancelled("stop")),
                mock.patch("subprocess.run", side_effect=fake_rm),
            ):
                with self.assertRaises(Cancelled):
                    runtime.run_stage_in_worker("asr", series, source, episode, {}, runtimes=cfg)
            self.assertEqual(len(rm_calls), 1)
            self.assertEqual(rm_calls[0][:4], ["podman", "rm", "-f", "-t"])
            self.assertEqual(rm_calls[0][4], "5")

            rm_calls.clear()
            with (
                mock.patch("seriesdub.runtime.detect_engine", return_value="podman"),
                mock.patch("seriesdub.runtime.image_exists", return_value=True),
                mock.patch("seriesdub.runtime.run_streaming", side_effect=ProcessTimeout("boom")),
                mock.patch("subprocess.run", side_effect=fake_rm),
            ):
                with self.assertRaises(runtime.WorkerExecutionError):
                    runtime.run_stage_in_worker("asr", series, source, episode, {}, runtimes=cfg)
            self.assertEqual(len(rm_calls), 1)

    def test_run_stage_strict_container_errors_when_missing(self) -> None:
        cfg = runtime.load_runtimes(REPO_ROOT / "config" / "runtimes.toml")
        cfg.fallback_to_local = False
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "series"
            source = series / "inbox" / "S01E01.mkv"
            episode = series / "episodes" / "S01E01"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"")
            with mock.patch("seriesdub.runtime.image_exists", return_value=False):
                with self.assertRaises(runtime.WorkerExecutionError):
                    runtime.run_stage_in_worker(
                        "inventory", series, source, episode, {}, runtimes=cfg, mode="podman"
                    )

    def test_entrypoint_cli_and_retryable_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload_path = root / "payload.json"
            out_path = root / "out.json"
            env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
            proc = subprocess.run(
                [sys.executable, "-m", "seriesdub.entrypoint", "--stage", "unknown"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)

            series = root / "series"
            source = series / "inbox" / "ep.mkv"
            episode = series / "episodes" / "ep"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"")
            payload_path.write_text(
                json.dumps(
                    {
                        "series": str(series),
                        "source": str(source),
                        "episode": str(episode),
                        "config": {},
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.object(
                entrypoint, "resolve_stage_callable", return_value=lambda *a: {"status": "ok"}
            ):
                rc = entrypoint.main(
                    [
                        "--stage",
                        "mux",
                        "--payload",
                        str(payload_path),
                        "--output",
                        str(out_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), {"status": "ok"})

            def raise_conn(*_args):
                raise ConnectionRefusedError("llm down")

            with mock.patch.object(entrypoint, "resolve_stage_callable", return_value=raise_conn):
                rc_retry = entrypoint.main(
                    [
                        "--stage",
                        "translate",
                        "--payload",
                        str(payload_path),
                        "--output",
                        str(out_path),
                    ]
                )
            self.assertEqual(rc_retry, entrypoint.EXIT_RETRY)

    def test_structured_error_strips_traceback_and_formats_missing_program(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "series"
            source = series / "inbox" / "S01E01.mkv"
            episode = series / "episodes" / "S01E01"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"")

            logged: list[str] = []

            def fake_stream(cmd, on_line, **_kwargs):
                err_payload = json.dumps(
                    {
                        "error": "cannot find program 'demucs'",
                        "error_type": "FileNotFoundError",
                        "stage": "separate",
                        "retryable": False,
                        "traceback": (
                            "Traceback (most recent call last):\n  File x.py\nFileNotFoundError"
                        ),
                    }
                )
                on_line("err", err_payload)
                return 1

            with mock.patch("seriesdub.runtime.run_streaming", side_effect=fake_stream):
                with self.assertRaises(runtime.WorkerExecutionError) as ctx:
                    runtime.run_stage_in_worker(
                        "separate", series, source, episode, {}, mode="local", log=logged.append
                    )
            msg = str(ctx.exception)
            self.assertIn("cannot find program 'demucs'", msg)
            self.assertNotIn("Traceback", msg)
            self.assertTrue(any("Traceback" in line for line in logged))

    def test_sweep_stale_gpu_containers_filters_by_root_and_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root_a = (Path(tmp) / "root_a").resolve()
            root_b = (Path(tmp) / "root_b").resolve()
            root_a.mkdir()
            root_b.mkdir()

            ps_payload = json.dumps(
                [
                    {
                        "Id": "111111111111",
                        "Names": ["seriesdub-asr-leftover"],
                        "Status": "Up 4 minutes",
                        "Labels": {
                            "seriesdub.managed": "true",
                            "seriesdub.worker": "asr_diarize_worker",
                            "seriesdub.stage": "asr",
                            "seriesdub.gpu": "true",
                            "seriesdub.root": str(root_a),
                        },
                    },
                    {
                        "Id": "222222222222",
                        "Names": ["seriesdub-llm-leftover"],
                        "Status": "Exited (137)",
                        "Labels": {
                            "seriesdub.managed": "true",
                            "seriesdub.worker": "llm_server",
                            "seriesdub.gpu": "true",
                            "seriesdub.root": str(root_a),
                        },
                    },
                    {
                        "Id": "333333333333",
                        "Names": ["seriesdub-mux-cpu"],
                        "Status": "Up 10 seconds",
                        "Labels": {
                            "seriesdub.managed": "true",
                            "seriesdub.worker": "mux_worker",
                            "seriesdub.stage": "mux",
                            "seriesdub.gpu": "false",
                            "seriesdub.root": str(root_a),
                        },
                    },
                    {
                        "Id": "444444444444",
                        "Names": ["seriesdub-tts-other-root"],
                        "Status": "Up 2 minutes",
                        "Labels": {
                            "seriesdub.managed": "true",
                            "seriesdub.worker": "tts_worker",
                            "seriesdub.stage": "tts",
                            "seriesdub.gpu": "true",
                            "seriesdub.root": str(root_b),
                        },
                    },
                    {
                        "Id": "555555555555",
                        "Names": ["seriesdub-asr-legacy"],
                        "Status": "Up 1 hour",
                        "Labels": {
                            "seriesdub.managed": "true",
                            "seriesdub.worker": "asr_diarize_worker",
                            "seriesdub.stage": "asr",
                        },
                    },
                ]
            )
            rm_targets: list[str] = []

            def fake_run(cmd, **_kwargs):
                if cmd[1] == "ps":
                    self.assertIn("-a", cmd)
                    return subprocess.CompletedProcess(cmd, 0, stdout=ps_payload, stderr="")
                if cmd[1] == "rm":
                    rm_targets.append(cmd[-1])
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                raise AssertionError(f"unexpected cmd: {cmd}")

            logs: list[str] = []
            with (
                mock.patch("seriesdub.runtime.detect_engine", return_value="podman"),
                mock.patch("subprocess.run", side_effect=fake_run),
            ):
                removed = runtime.sweep_stale_gpu_containers(root_a, log=logs.append)
            self.assertEqual(removed, ["seriesdub-asr-leftover", "seriesdub-llm-leftover"])
            self.assertEqual(rm_targets, ["seriesdub-asr-leftover", "seriesdub-llm-leftover"])
            self.assertEqual(len(logs), 2)

            rm_targets.clear()
            with (
                mock.patch("seriesdub.runtime.detect_engine", return_value="podman"),
                mock.patch("subprocess.run", side_effect=fake_run),
            ):
                removed_all = runtime.sweep_stale_gpu_containers(root_a, include_unscoped=True)
            self.assertEqual(
                removed_all,
                ["seriesdub-asr-leftover", "seriesdub-llm-leftover", "seriesdub-asr-legacy"],
            )


if __name__ == "__main__":
    unittest.main()
