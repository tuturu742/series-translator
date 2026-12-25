"""Subprocess and container entrypoint for SeriesDub stage workers.

Invokes a registered SeriesDub pass function with the shared worker contract:
    fn(series: Path, source: Path, episode: Path, config: dict) -> dict

Usage:
    python3 -m seriesdub.entrypoint --stage inventory \\
        --payload /work/payload.json --output /work/report.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

EXIT_RETRY = 75  # EX_TEMPFAIL: transient failure, safe to retry

STAGE_TARGETS: dict[str, tuple[str, str]] = {
    "inventory": ("seriesdub.media_worker", "inventory"),
    "sync": ("seriesdub.audio", "sync"),
    "video_clean": ("seriesdub.media_worker", "video_clean"),
    "separate": ("seriesdub.audio", "separate"),
    "asr": ("seriesdub.audio", "asr"),
    "diarize": ("seriesdub.audio", "diarize"),
    "wiki_index": ("seriesdub.knowledge", "wiki_index"),
    "translate": ("seriesdub.knowledge", "translate"),
    "tts": ("seriesdub.audio", "tts"),
    "mux": ("seriesdub.media_worker", "mux"),
}


def resolve_stage_callable(stage: str) -> Callable[..., dict[str, Any]]:
    if stage not in STAGE_TARGETS:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {sorted(STAGE_TARGETS)}")
    module_name, func_name = STAGE_TARGETS[stage]
    module = importlib.import_module(module_name)
    fn = getattr(module, func_name, None)
    if fn is None or not callable(fn):
        raise AttributeError(f"Stage callable {module_name}:{func_name} not found")
    return fn


def _is_retryable(exc: BaseException) -> bool:
    if getattr(exc, "retryable", False):
        return True
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, urllib.error.HTTPError):
        return 500 <= exc.code < 600 or exc.code == 429
    return isinstance(exc, urllib.error.URLError)


def run_payload(stage: str, payload: dict[str, Any]) -> dict[str, Any]:
    series = Path(payload["series"])
    source = Path(payload["source"])
    episode = Path(payload["episode"])
    config = payload.get("config", {})
    if not isinstance(config, dict):
        raise TypeError("payload['config'] must be a dict")
    (episode / "work").mkdir(parents=True, exist_ok=True)
    (episode / "out").mkdir(parents=True, exist_ok=True)
    fn = resolve_stage_callable(stage)
    result = fn(series, source, episode, config)
    if not isinstance(result, dict):
        raise TypeError(f"Stage {stage!r} returned {type(result).__name__}, expected dict")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SeriesDub isolated worker entrypoint")
    parser.add_argument("--stage", required=True, choices=sorted(STAGE_TARGETS))
    parser.add_argument("--payload", type=Path, help="Path to JSON payload file (default: stdin)")
    parser.add_argument(
        "--output", type=Path, help="Path to JSON report output file (default: stdout)"
    )
    args = parser.parse_args(argv)

    try:
        raw = args.payload.read_text(encoding="utf-8") if args.payload else sys.stdin.read()
        payload = json.loads(raw)
        report = run_payload(args.stage, payload)
        encoded = json.dumps(report, ensure_ascii=False, indent=2)
        out_path = args.output or (
            Path(payload["result_path"]) if payload.get("result_path") else None
        )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(out_path.suffix + ".tmp")
            tmp.write_text(encoded, encoding="utf-8")
            tmp.replace(out_path)
        else:
            sys.stdout.write(encoded + "\n")
        return 0
    except Exception as exc:
        retryable = _is_retryable(exc)
        if isinstance(exc, FileNotFoundError) and exc.filename:
            message = f"cannot find program {exc.filename!r}"
        else:
            message = str(exc)
        err = {
            "error": message,
            "error_type": type(exc).__name__,
            "stage": args.stage,
            "retryable": retryable,
            "traceback": traceback.format_exc(),
        }
        sys.stderr.write(json.dumps(err, ensure_ascii=False) + "\n")
        return EXIT_RETRY if retryable else 1


if __name__ == "__main__":
    raise SystemExit(main())
