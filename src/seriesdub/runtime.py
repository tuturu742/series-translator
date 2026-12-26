"""Containerized and subprocess worker runtime layer for SeriesDub Manager.

Supports isolated Podman/Docker stage workers with AMD Strix Halo (gfx1151)
ROCm/HIP and Vulkan passthrough, command-based workers, and cancellable
subprocess local fallback via `python3 -m seriesdub.entrypoint`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
import uuid
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .entrypoint import EXIT_RETRY, STAGE_TARGETS
from .proc import ProcessTimeout, run_streaming

STAGE_WORKERS: dict[str, str] = {
    "inventory": "media_worker",
    "sync": "sub_sync_worker",
    "video_clean": "video_clean_worker",
    "separate": "asr_diarize_worker",
    "asr": "asr_diarize_worker",
    "diarize": "asr_diarize_worker",
    "wiki_index": "wiki_worker",
    "translate": "llm_worker",
    "tts": "tts_worker",
    "mux": "mux_worker",
}

GPU_STAGES: frozenset[str] = frozenset(
    {
        "video_clean",
        "separate",
        "asr",
        "diarize",
        "translate",
        "tts",
    }
)

GPU_WORKERS: frozenset[str] = frozenset(
    {
        "video_clean_worker",
        "asr_diarize_worker",
        "llm_worker",
        "tts_worker",
        "llm_server",
    }
)

DEFAULT_ROCM_DEVICES: tuple[str, ...] = ("/dev/kfd", "/dev/dri")
DEFAULT_ROCM_EXTRA_ARGS: tuple[str, ...] = (
    "--group-add=keep-groups",
    "--security-opt=seccomp=unconfined",
)
DEFAULT_ROCM_ENV: dict[str, str] = {
    "HSA_OVERRIDE_GFX_VERSION": "11.5.1",
    "ROCR_VISIBLE_DEVICES": "0",
    "HIP_VISIBLE_DEVICES": "0",
    "GPU_MAX_HEAP_SIZE": "100",
    "GPU_MAX_ALLOC_PERCENT": "100",
    "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True",
    "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "1",
}

DEFAULT_VULKAN_DEVICES: tuple[str, ...] = ("/dev/dri",)
DEFAULT_VULKAN_EXTRA_ARGS: tuple[str, ...] = ("--group-add=keep-groups",)
DEFAULT_VULKAN_ENV: dict[str, str] = {
    "GGML_VK_VISIBLE_DEVICES": "0",
    "RADV_PERFTEST": "aco",
}


class WorkerExecutionError(RuntimeError):
    """Raised when a containerized, command, or local subprocess worker fails."""

    def __init__(
        self,
        message: str,
        *,
        stage: str | None = None,
        worker: str | None = None,
        returncode: int | None = None,
        stdout: str = "",
        stderr: str = "",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.worker = worker
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.retryable = retryable


@dataclass(slots=True)
class WorkerSpec:
    name: str
    image: str
    containerfile: str
    kind: str = "container"  # "container" | "command"
    command: list[str] = field(default_factory=list)
    gpu: bool = False
    backend: str = "cpu"  # "cpu" | "rocm" | "vulkan"
    stages: list[str] = field(default_factory=list)
    devices: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    mounts: list[str] = field(default_factory=list)
    extra_args: list[str] = field(default_factory=list)
    memory_limit_gb: int | None = None
    shm_size: str | None = None
    ipc_mode: str | None = None
    network: str | None = "none"
    timeout_s: float | None = None


@dataclass(slots=True)
class RuntimeConfig:
    engine: str = "auto"  # "auto" | "podman" | "docker" | "local"
    fallback_to_local: bool = True
    gpu_arch: str = "gfx1151"
    unified_memory_gb: int = 128
    ipc_mode: str = "private"
    default_shm_size: str = "16g"
    mount_repo: bool = True
    workers: dict[str, WorkerSpec] = field(default_factory=dict)

    def worker_for_stage(self, stage: str) -> WorkerSpec:
        for spec in self.workers.values():
            if stage in spec.stages:
                return spec
        worker_name = STAGE_WORKERS.get(stage)
        if worker_name and worker_name in self.workers:
            return self.workers[worker_name]
        raise ValueError(f"No worker configured for stage {stage!r}")


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    if here.parents[1].name == "src":
        return here.parents[2]
    return here.parents[1]


def _default_workers(
    rocm_devices: list[str],
    rocm_extra: list[str],
    rocm_env: dict[str, str],
    vk_devices: list[str],
    vk_extra: list[str],
    vk_env: dict[str, str],
    ipc_mode: str,
    shm_size: str,
) -> dict[str, WorkerSpec]:
    return {
        "media_worker": WorkerSpec(
            name="media_worker",
            image="localhost/seriesdub-media-worker:latest",
            containerfile="workers/media_worker/Containerfile",
            gpu=False,
            backend="cpu",
            stages=["inventory"],
            memory_limit_gb=16,
            network="none",
            timeout_s=7200,
        ),
        "sub_sync_worker": WorkerSpec(
            name="sub_sync_worker",
            image="localhost/seriesdub-sub-sync-worker:latest",
            containerfile="workers/sub_sync_worker/Containerfile",
            gpu=False,
            backend="cpu",
            stages=["sync"],
            memory_limit_gb=16,
            network="none",
            timeout_s=7200,
        ),
        "video_clean_worker": WorkerSpec(
            name="video_clean_worker",
            image="localhost/seriesdub-video-clean-worker:latest",
            containerfile="workers/video_clean_worker/Containerfile",
            gpu=True,
            backend="vulkan",
            stages=["video_clean"],
            devices=list(vk_devices),
            env=dict(vk_env),
            extra_args=list(vk_extra),
            memory_limit_gb=48,
            shm_size=shm_size,
            ipc_mode=ipc_mode,
            network="none",
            timeout_s=21600,
        ),
        "asr_diarize_worker": WorkerSpec(
            name="asr_diarize_worker",
            image="localhost/seriesdub-asr-diarize-worker:latest",
            containerfile="workers/asr_diarize_worker/Containerfile",
            gpu=True,
            backend="rocm",
            stages=["separate", "asr", "diarize"],
            devices=list(rocm_devices),
            env=dict(rocm_env),
            extra_args=list(rocm_extra),
            memory_limit_gb=48,
            shm_size=shm_size,
            ipc_mode=ipc_mode,
            network="none",
            timeout_s=21600,
        ),
        "wiki_worker": WorkerSpec(
            name="wiki_worker",
            image="localhost/seriesdub-wiki-worker:latest",
            containerfile="workers/wiki_worker/Containerfile",
            gpu=False,
            backend="cpu",
            stages=["wiki_index"],
            memory_limit_gb=16,
            network="none",
            timeout_s=7200,
        ),
        "llm_worker": WorkerSpec(
            name="llm_worker",
            image="localhost/seriesdub-llm-worker:latest",
            containerfile="workers/llm_worker/Containerfile",
            gpu=True,
            backend="vulkan",
            stages=["translate"],
            devices=list(vk_devices),
            env=dict(vk_env),
            extra_args=list(vk_extra),
            memory_limit_gb=96,
            shm_size=shm_size,
            ipc_mode=ipc_mode,
            network="host",
            timeout_s=21600,
        ),
        "tts_worker": WorkerSpec(
            name="tts_worker",
            image="localhost/seriesdub-tts-worker:latest",
            containerfile="workers/tts_worker/Containerfile",
            gpu=True,
            backend="rocm",
            stages=["tts"],
            devices=list(rocm_devices),
            env=dict(rocm_env),
            extra_args=list(rocm_extra),
            memory_limit_gb=48,
            shm_size=shm_size,
            ipc_mode=ipc_mode,
            network="none",
            timeout_s=21600,
        ),
        "mux_worker": WorkerSpec(
            name="mux_worker",
            image="localhost/seriesdub-mux-worker:latest",
            containerfile="workers/mux_worker/Containerfile",
            gpu=False,
            backend="cpu",
            stages=["mux"],
            memory_limit_gb=16,
            network="none",
            timeout_s=7200,
        ),
    }


def _infer_backend(devices: list[str], base_backend: str | None) -> str:
    if "/dev/kfd" in devices:
        return "rocm"
    if "/dev/dri" in devices:
        return base_backend if base_backend in ("rocm", "vulkan") else "vulkan"
    return base_backend or "cpu"


def load_runtimes(path: Path | None = None) -> RuntimeConfig:
    """Load config/runtimes.toml and merge with Strix Halo defaults.

    Accepts both the strict seriesdub.config.RuntimesConfig schema
    ([workers.<name>] with kind/image/command/devices/env/mounts/network/timeout_s)
    and optional extended [runtime] fields.
    """
    candidate = path if path is not None else (_repo_root() / "config" / "runtimes.toml")
    raw: dict[str, Any] = {}
    if candidate.is_file():
        raw = tomllib.loads(candidate.read_text(encoding="utf-8"))

    rt = raw.get("runtime", {})
    rocm_cfg = rt.get("rocm_defaults", {})
    vk_cfg = rt.get("vulkan_defaults", {})

    rocm_devices = list(rocm_cfg.get("devices", DEFAULT_ROCM_DEVICES))
    rocm_extra = list(rocm_cfg.get("extra_args", DEFAULT_ROCM_EXTRA_ARGS))
    rocm_env = {**DEFAULT_ROCM_ENV, **{str(k): str(v) for k, v in rocm_cfg.get("env", {}).items()}}

    vk_devices = list(vk_cfg.get("devices", DEFAULT_VULKAN_DEVICES))
    vk_extra = list(vk_cfg.get("extra_args", DEFAULT_VULKAN_EXTRA_ARGS))
    vk_env = {**DEFAULT_VULKAN_ENV, **{str(k): str(v) for k, v in vk_cfg.get("env", {}).items()}}

    ipc_mode = str(rt.get("ipc_mode", "private"))
    shm_size = str(rt.get("default_shm_size", "16g"))

    workers = _default_workers(
        rocm_devices, rocm_extra, rocm_env, vk_devices, vk_extra, vk_env, ipc_mode, shm_size
    )

    for name, cfg in raw.get("workers", {}).items():
        base = workers.get(name)
        explicit_devices = list(cfg["devices"]) if "devices" in cfg else None
        backend = str(
            cfg.get(
                "backend",
                _infer_backend(
                    explicit_devices
                    if explicit_devices is not None
                    else (base.devices if base else []),
                    base.backend if base else None,
                ),
            )
        )
        gpu = bool(cfg.get("gpu", base.gpu if base else backend in ("rocm", "vulkan")))

        if backend == "rocm":
            backend_devices, backend_extra, backend_env = rocm_devices, rocm_extra, rocm_env
        elif backend == "vulkan":
            backend_devices, backend_extra, backend_env = vk_devices, vk_extra, vk_env
        else:
            backend_devices, backend_extra, backend_env = [], [], {}

        devices = explicit_devices if explicit_devices is not None else list(backend_devices)
        extra_args = list(cfg["extra_args"]) if "extra_args" in cfg else list(backend_extra)
        env = dict(backend_env)
        if isinstance(cfg.get("env"), dict):
            env.update({str(k): str(v) for k, v in cfg["env"].items()})

        workers[name] = WorkerSpec(
            name=name,
            image=str(
                cfg.get("image", base.image if base else f"localhost/seriesdub-{name}:latest")
            ),
            containerfile=str(
                cfg.get(
                    "containerfile",
                    base.containerfile if base else f"workers/{name}/Containerfile",
                )
            ),
            kind=str(cfg.get("kind", base.kind if base else "container")),
            command=list(cfg.get("command", base.command if base else [])),
            gpu=gpu,
            backend=backend,
            stages=list(cfg.get("stages", base.stages if base else [])),
            devices=devices,
            env=env,
            mounts=list(cfg.get("mounts", base.mounts if base else [])),
            extra_args=extra_args,
            memory_limit_gb=cfg.get("memory_limit_gb", base.memory_limit_gb if base else None),
            shm_size=cfg.get("shm_size", shm_size if gpu else (base.shm_size if base else None)),
            ipc_mode=cfg.get("ipc_mode", ipc_mode if gpu else (base.ipc_mode if base else None)),
            network=cfg.get("network", base.network if base else "none"),
            timeout_s=cfg.get("timeout_s", base.timeout_s if base else None),
        )

    return RuntimeConfig(
        engine=str(rt.get("engine", "auto")),
        fallback_to_local=bool(rt.get("fallback_to_local", True)),
        gpu_arch=str(rt.get("gpu_arch", "gfx1151")),
        unified_memory_gb=int(rt.get("unified_memory_gb", 128)),
        ipc_mode=ipc_mode,
        default_shm_size=shm_size,
        mount_repo=bool(rt.get("mount_repo", True)),
        workers=workers,
    )


def detect_engine(preferred: str = "auto") -> str:
    """Detect container runtime: prefers podman, then docker, else local."""
    pref = preferred.lower()
    if pref == "local":
        return "local"
    if pref in ("podman", "docker"):
        return pref if shutil.which(pref) else "local"
    for candidate in ("podman", "docker"):
        if shutil.which(candidate):
            return candidate
    return "local"


def image_exists(engine: str, image: str) -> bool:
    """Return True if the image is available in the local container store."""
    if engine not in ("podman", "docker") or not shutil.which(engine):
        return False
    cmd = (
        [engine, "image", "exists", image]
        if engine == "podman"
        else [engine, "image", "inspect", image]
    )
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return proc.returncode == 0


def build_image_command(
    worker: WorkerSpec, repo_root: Path | None = None, *, engine: str = "podman"
) -> list[str]:
    """Construct container image build command for a worker."""
    root = (repo_root or _repo_root()).resolve()
    cfile = Path(worker.containerfile)
    if not cfile.is_absolute():
        cfile = root / cfile
    return [engine, "build", "-t", worker.image, "-f", str(cfile), str(root)]


def build_worker_image(
    worker: WorkerSpec,
    repo_root: Path | None = None,
    *,
    engine: str = "auto",
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    resolved = detect_engine(engine)
    if resolved == "local":
        raise WorkerExecutionError(
            "No container engine (podman/docker) available to build images",
            worker=worker.name,
        )
    cmd = build_image_command(worker, repo_root, engine=resolved)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise WorkerExecutionError(
            f"Failed to build image {worker.image}: {proc.stderr[-1500:]}",
            worker=worker.name,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    return proc


def _dedupe_mounts(mounts: list[tuple[Path, str, str]]) -> list[tuple[Path, str, str]]:
    """Deduplicate identical target mounts, preferring rw over ro."""
    by_target: dict[str, tuple[Path, str, str]] = {}
    for host_path, container_path, mode in mounts:
        resolved = host_path.resolve()
        existing = by_target.get(container_path)
        if existing is None or (existing[2] == "ro" and mode == "rw"):
            by_target[container_path] = (resolved, container_path, mode)
    result: list[tuple[Path, str, str]] = []
    ordered = sorted(by_target.values(), key=lambda m: len(Path(m[1]).parts))
    for host_path, container_path, mode in ordered:
        covered = False
        if str(host_path) == container_path:
            for p_host, p_cont, p_mode in result:
                if str(p_host) == p_cont and (p_mode == "rw" or p_mode == mode):
                    try:
                        host_path.relative_to(p_host)
                        covered = True
                        break
                    except ValueError:
                        pass
        if not covered:
            result.append((host_path, container_path, mode))
    return result


def collect_input_mounts(
    series: Path,
    source: Path,
    episode: Path,
    config: dict[str, Any],
    extra_inputs: Sequence[Path] | None = None,
) -> list[tuple[Path, str, str]]:
    """Collect container bind mounts covering series, episode, source, and symlink targets."""
    series_p = series.resolve()
    episode_p = episode.resolve()
    mounts: list[tuple[Path, str, str]] = [
        (series_p, str(series_p), "rw"),
        (episode_p, str(episode_p), "rw"),
    ]

    candidates: list[Path] = [source]
    if extra_inputs:
        candidates.extend(extra_inputs)

    # Discover sibling sidecars next to `source` (including symlinks pointing elsewhere)
    source_dir = source.parent
    if source_dir.is_dir():
        prefix = source.stem + "."
        for entry in source_dir.iterdir():
            if entry.name.startswith(prefix):
                candidates.append(entry)

    # Discover track/replacement paths listed in worker manifest or canonical manifest
    for rel in {str(config.get("_manifest", "manifest.json")), "manifest.json"}:
        mpath = episode_p / rel
        if mpath.is_file():
            try:
                data = json.loads(mpath.read_text(encoding="utf-8"))
                for tr in data.get("tracks", []):
                    if isinstance(tr, dict):
                        for key in ("path", "replacement"):
                            val = tr.get(key)
                            if isinstance(val, str) and val:
                                candidates.append(Path(val))
                for sc in data.get("sidecars", []):
                    if isinstance(sc, str) and sc:
                        candidates.append(Path(sc))
            except (OSError, ValueError):
                pass

    # Mount resolved target files/directories for any input outside series_p & episode_p
    for item in candidates:
        if not item.exists():
            continue
        # Mount parent of unresolved path if outside series/episode (e.g. direct source outside)
        unresolved_parent = item.parent.resolve()
        if not (
            unresolved_parent.is_relative_to(series_p)
            or unresolved_parent.is_relative_to(episode_p)
        ):
            mounts.append((unresolved_parent, str(unresolved_parent), "ro"))
        # Mount resolved symlink target directly (file or dir) so links into external libraries work
        resolved = item.resolve()
        if not (resolved.is_relative_to(series_p) or resolved.is_relative_to(episode_p)):
            mounts.append((resolved, str(resolved), "ro"))

    return _dedupe_mounts(mounts)


def build_run_command(
    worker: WorkerSpec,
    command: list[str],
    mounts: list[tuple[Path, str, str]] | None = None,
    *,
    engine: str = "podman",
    extra_env: dict[str, str] | None = None,
    container_name: str | None = None,
    labels: dict[str, str] | None = None,
    check_devices: bool = False,
) -> list[str]:
    """Build a Podman/Docker `run` command for an isolated worker."""
    cmd: list[str] = [engine, "run", "--rm"]
    if container_name:
        cmd.extend(["--name", container_name])

    all_labels = {"seriesdub.managed": "true", "seriesdub.worker": worker.name}
    if labels:
        all_labels.update({str(k): str(v) for k, v in labels.items()})
    for key, value in sorted(all_labels.items()):
        cmd.extend(["--label", f"{key}={value}"])

    if worker.network:
        cmd.extend(["--network", worker.network])
    if worker.memory_limit_gb:
        cmd.extend(["--memory", f"{worker.memory_limit_gb}g"])
    if worker.shm_size and worker.ipc_mode != "host":  # podman refuses the combination
        cmd.extend(["--shm-size", worker.shm_size])
    if worker.ipc_mode:
        cmd.extend(["--ipc", worker.ipc_mode])

    for arg in worker.extra_args:
        if engine == "docker" and arg == "--group-add=keep-groups":
            cmd.extend(["--group-add=video", "--group-add=render"])
        else:
            cmd.append(arg)

    for dev in worker.devices:
        if not check_devices or Path(dev).exists():
            cmd.extend(["--device", f"{dev}:{dev}"])

    merged_env = dict(worker.env)
    if extra_env:
        merged_env.update({str(k): str(v) for k, v in extra_env.items()})
    for key, value in sorted(merged_env.items()):
        cmd.extend(["-e", f"{key}={value}"])

    for host_path, container_path, mode in _dedupe_mounts(mounts or []):
        cmd.extend(["-v", f"{host_path}:{container_path}:{mode}"])
    for extra_mount in worker.mounts:
        cmd.extend(["-v", os.path.expanduser(extra_mount)])

    cmd.append(worker.image)
    cmd.extend(command)
    return cmd


def _infer_root(series: Path) -> Path:
    resolved = series.resolve()
    if resolved.parent.name == "series":
        return resolved.parents[1]
    return resolved


def _parse_ps_json(raw: str, engine: str) -> list[dict[str, Any]]:
    raw = raw.strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        items = []
        for line in raw.splitlines():
            line = line.strip()
            if line:
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    workers: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        labels = item.get("Labels") or {}
        if isinstance(labels, str):
            parsed_labels: dict[str, str] = {}
            for pair in labels.split(","):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    parsed_labels[k.strip()] = v.strip()
            labels = parsed_labels
        names = item.get("Names")
        name = names[0] if isinstance(names, list) and names else str(names or item.get("ID", ""))
        workers.append(
            {
                "id": str(item.get("Id") or item.get("ID") or "")[:12],
                "name": name,
                "image": str(item.get("Image", "")),
                "status": str(item.get("Status") or item.get("State") or ""),
                "worker": labels.get("seriesdub.worker", ""),
                "stage": labels.get("seriesdub.stage", ""),
                "episode": labels.get("seriesdub.episode", ""),
                "gpu": labels.get("seriesdub.gpu", ""),
                "root": labels.get("seriesdub.root", ""),
                "engine": engine,
            }
        )
    return workers


def list_active_workers(engine: str = "auto") -> list[dict[str, Any]]:
    """Return currently running SeriesDub worker containers for TUI telemetry."""
    resolved = detect_engine(engine)
    if resolved == "local":
        return []
    try:
        proc = subprocess.run(
            [resolved, "ps", "--filter", "label=seriesdub.managed=true", "--format", "json"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return _parse_ps_json(proc.stdout, resolved)


def sweep_stale_gpu_containers(
    root: Path,
    *,
    engine: str = "auto",
    include_unscoped: bool = False,
    log: Callable[[str], None] | None = None,
) -> list[str]:
    """Remove leftover GPU worker and llm_server containers for `root`.

    Call only while the single-GPU lease for `root` is held (e.g. right after
    acquiring `GpuLease.hold`), so no live GPU container for `root` can be killed.
    Containers from other roots are left alone; containers without a `seriesdub.root`
    label are skipped unless `include_unscoped=True`.
    """
    resolved = detect_engine(engine)
    if resolved == "local":
        return []
    try:
        proc = subprocess.run(
            [
                resolved,
                "ps",
                "-a",
                "--filter",
                "label=seriesdub.managed=true",
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []

    target_root = str(root.resolve())
    removed: list[str] = []
    for entry in _parse_ps_json(proc.stdout, resolved):
        is_gpu = (
            entry["gpu"] == "true" or entry["worker"] in GPU_WORKERS or entry["stage"] in GPU_STAGES
        )
        if not is_gpu:
            continue
        c_root = entry["root"]
        if c_root:
            if c_root != target_root:
                continue
        elif not include_unscoped:
            continue
        target = entry["name"] or entry["id"]
        if not target:
            continue
        try:
            rm = subprocess.run(
                [resolved, "rm", "-f", "-t", "5", target],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if rm.returncode == 0:
                removed.append(target)
                if log is not None:
                    detail = "/".join(p for p in (entry["worker"], entry["stage"]) if p) or "gpu"
                    log(f"[runtime] removed leftover GPU container {target} ({detail})")
        except (OSError, subprocess.SubprocessError):
            continue
    return removed


def _local_python_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    src_dir = _repo_root() / "src"
    if src_dir.is_dir():
        existing = env.get("PYTHONPATH", "")
        parts = [p for p in existing.split(os.pathsep) if p]
        if str(src_dir) not in parts:
            env["PYTHONPATH"] = os.pathsep.join([str(src_dir), *parts])
    return env


def run_stage_in_worker(
    stage: str,
    series: Path,
    source: Path,
    episode: Path,
    config: dict[str, Any],
    *,
    runtimes: RuntimeConfig | None = None,
    mode: str | None = None,
    timeout: int | float | None = None,
    check_cancel: Callable[[], None] = lambda: None,
    lease_fd: int | None = None,
    progress: Callable[[float, str], None] | None = None,
    log: Callable[[str], None] | None = None,
    extra_inputs: Sequence[Path] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Execute a SeriesDub stage via container, command worker, or local subprocess.

    Streams stdout/stderr through `proc.run_streaming`, forwards `lease_fd` so the
    GPU lock stays held by the worker process, honours `check_cancel`, parses JSON
    progress lines `{"progress": 0.4, "message": "..."}`, stops orphaned containers
    with `<engine> rm -f -t 5 <name>` on abort/timeout, and maps exit code 75 to
    `WorkerExecutionError(..., retryable=True)`.
    """
    if stage not in STAGE_TARGETS and not (runtimes and stage in STAGE_WORKERS):
        raise ValueError(f"Unknown stage {stage!r}")
    cfg = runtimes or load_runtimes()
    worker = cfg.worker_for_stage(stage)

    series_p = series.resolve()
    episode_p = episode.resolve()
    work_dir = episode_p / "work"
    out_dir = episode_p / "out"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    effective_timeout = timeout if timeout is not None else worker.timeout_s
    preferred = mode or os.environ.get("SERIESDUB_RUNTIME") or cfg.engine
    engine = detect_engine(preferred)

    token = uuid.uuid4().hex[:10]
    payload_path = work_dir / f".runtime_{stage}_{token}_payload.json"
    report_path = work_dir / f".runtime_{stage}_{token}_report.json"

    payload = {
        "stage": stage,
        "series": str(series_p),
        "source": str(source.resolve()),
        "episode": str(episode_p),
        "work_dir": str(work_dir),
        "result_path": str(report_path),
        "config": config,
    }
    payload_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    container_name: str | None = None
    container_engine: str | None = None
    fallback_note = ""
    cmd_env: dict[str, str] | None = None

    if worker.kind == "command":
        if not worker.command:
            payload_path.unlink(missing_ok=True)
            raise WorkerExecutionError(
                f"Worker {worker.name!r} has kind='command' with empty command",
                stage=stage,
                worker=worker.name,
            )
        cmd = [*(os.path.expanduser(c) for c in worker.command), str(payload_path)]
        cmd_env = _local_python_env(worker.env)
    elif worker.kind == "container":
        have_engine = engine in ("podman", "docker")
        have_image = have_engine and image_exists(engine, worker.image)
        if have_engine and have_image:
            container_engine = engine
            container_name = f"seriesdub-{worker.name}-{token}"
            mounts = collect_input_mounts(series, source, episode, config, extra_inputs)
            if cfg.mount_repo:
                mounts.append((_repo_root(), "/app", "ro"))
            container_cmd = [
                *worker.command,
                "--stage",
                stage,
                "--payload",
                str(payload_path),
                "--output",
                str(report_path),
            ]
            cmd = build_run_command(
                worker,
                container_cmd,
                mounts=mounts,
                engine=engine,
                extra_env={"PYTHONPATH": "/app/src"},
                container_name=container_name,
                labels={
                    "seriesdub.stage": stage,
                    "seriesdub.episode": episode_p.name,
                    "seriesdub.series": series_p.name,
                    "seriesdub.gpu": "true" if (worker.gpu or stage in GPU_STAGES) else "false",
                    "seriesdub.root": str((root or _infer_root(series_p)).resolve()),
                },
                check_devices=True,
            )
        else:
            if preferred in ("podman", "docker") and not cfg.fallback_to_local:
                payload_path.unlink(missing_ok=True)
                raise WorkerExecutionError(
                    f"Container image {worker.image!r} unavailable in {engine!r} "
                    f"for worker {worker.name!r} and fallback_to_local=False",
                    stage=stage,
                    worker=worker.name,
                )
            if have_engine and not have_image:
                fallback_note = (
                    f" (container image {worker.image!r} was not found in {engine}; "
                    f"fell back to local execution)"
                )
                if log:
                    log(
                        f"[{worker.name}] image {worker.image!r} not found in {engine}; "
                        "falling back to local subprocess"
                    )
            cmd = [
                sys.executable,
                "-m",
                "seriesdub.entrypoint",
                "--stage",
                stage,
                "--payload",
                str(payload_path),
                "--output",
                str(report_path),
            ]
            cmd_env = _local_python_env()
    else:
        payload_path.unlink(missing_ok=True)
        raise WorkerExecutionError(
            f"Unsupported worker kind {worker.kind!r} for {worker.name!r}",
            stage=stage,
            worker=worker.name,
        )

    out_tail: deque[str] = deque(maxlen=25)
    err_tail: deque[str] = deque(maxlen=25)
    structured_error: str | None = None

    def on_line(stream: str, line: str) -> None:
        nonlocal structured_error
        if line.startswith("{"):
            try:
                msg = json.loads(line)
                if isinstance(msg, dict):
                    if "progress" in msg:
                        if progress is not None:
                            progress(float(msg["progress"]), str(msg.get("message", "")))
                        return
                    if "error" in msg and ("traceback" in msg or "error_type" in msg):
                        structured_error = str(msg["error"])
                        tb = msg.get("traceback")
                        if log is not None:
                            log(f"[{worker.name}] {structured_error}")
                            if isinstance(tb, str) and tb.strip():
                                for tb_line in tb.rstrip().splitlines():
                                    log(f"[{worker.name}] {tb_line}")
                        return
            except (ValueError, TypeError):
                pass
        (out_tail if stream == "out" else err_tail).append(line)
        if log is not None:
            log(f"[{worker.name}] {line}")

    pass_fds = () if lease_fd is None else (lease_fd,)

    try:
        try:
            code = run_streaming(
                cmd,
                on_line,
                check_cancel=check_cancel,
                timeout_s=effective_timeout,
                pass_fds=pass_fds,
                env=cmd_env,
            )
        except FileNotFoundError as exc:
            missing = exc.filename or cmd[0]
            raise WorkerExecutionError(
                f"{worker.name}: cannot find program {missing!r}{fallback_note}",
                stage=stage,
                worker=worker.name,
            ) from exc
        except BaseException as exc:
            if container_engine and container_name:
                try:
                    subprocess.run(
                        [container_engine, "rm", "-f", "-t", "5", container_name],
                        capture_output=True,
                        timeout=30,
                        check=False,
                    )
                except (OSError, subprocess.SubprocessError):
                    pass
            if isinstance(exc, ProcessTimeout):
                raise WorkerExecutionError(
                    f"{worker.name} timed out on stage {stage}: {exc}{fallback_note}",
                    stage=stage,
                    worker=worker.name,
                    stdout="\n".join(out_tail),
                    stderr="\n".join(err_tail),
                ) from exc
            raise

        if code != 0:
            err_text = "\n".join(err_tail)
            out_text = "\n".join(out_tail)
            detail = structured_error if structured_error is not None else (err_text or out_text)
            raise WorkerExecutionError(
                f"Worker {worker.name} failed on stage {stage} (exit {code})"
                f"{fallback_note}: {detail[-1500:]}",
                stage=stage,
                worker=worker.name,
                returncode=code,
                stdout=out_text,
                stderr=err_text,
                retryable=code == EXIT_RETRY,
            )
        if not report_path.is_file():
            raise WorkerExecutionError(
                f"Worker {worker.name} did not produce report file {report_path}{fallback_note}",
                stage=stage,
                worker=worker.name,
                returncode=code,
                stdout="\n".join(out_tail),
                stderr="\n".join(err_tail),
            )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise WorkerExecutionError(
                f"Worker {worker.name} wrote non-dict report for stage {stage}",
                stage=stage,
                worker=worker.name,
            )
        return report
    finally:
        for tmp in (payload_path, report_path):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
