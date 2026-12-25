"""ffprobe and ffmpeg."""

import json
import subprocess
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .proc import run_streaming

# Subtitles that Matroska can hold as they are; others are converted to SubRip.
COPY_SUBTITLES = {
    "subrip", "ass", "ssa", "webvtt", "hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle",
}  # fmt: skip


class MediaError(Exception):
    pass


def probe(path: Path) -> dict[str, Any]:
    cmd = ["ffprobe", "-v", "error", "-of", "json", "-show_format", "-show_streams", str(path)]
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120
        )
    except FileNotFoundError as e:
        raise MediaError("ffprobe is not installed") from e
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"ffprobe timed out on {path.name}") from e
    if p.returncode != 0:
        raise MediaError(f"cannot read {path.name}: {p.stderr.strip()[-500:]}")
    return json.loads(p.stdout)


def duration(info: dict[str, Any]) -> float:
    try:
        return float(info.get("format", {}).get("duration", 0))
    except ValueError:  # "N/A"
        return 0.0


def packet_counts(path: Path, kind: str) -> list[int]:
    """Packets in each stream of a kind ("s", "a"). Reads the whole file."""
    p = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            kind,
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        raise MediaError(f"cannot read {path.name}: {p.stderr.strip()[-500:]}")
    return [int(s.get("nb_read_packets", 0)) for s in json.loads(p.stdout)["streams"]]


def input_args(path: Path | str, shift_s: float = 0.0) -> list[str]:
    """Open a file so that it plays `shift_s` later, or earlier when negative."""
    if shift_s > 0:
        return ["-itsoffset", f"{shift_s:.3f}", "-i", str(path)]
    if shift_s < 0:
        return ["-ss", f"{-shift_s:.3f}", "-i", str(path)]
    return ["-i", str(path)]


def is_cover(stream: dict[str, Any]) -> bool:
    return bool(stream.get("disposition", {}).get("attached_pic"))


def ffmpeg(
    args: Sequence[str],
    duration_s: float = 0.0,
    progress: Callable[[float], None] = lambda _: None,
    check_cancel: Callable[[], None] = lambda: None,
) -> None:
    """Run ffmpeg, overwriting its output. Raises MediaError with the end of its log."""
    tail: deque[str] = deque(maxlen=20)

    def on_line(stream: str, line: str) -> None:
        if stream == "err":
            tail.append(line)
        elif line.startswith("out_time_us=") and duration_s > 0:
            value = line.partition("=")[2]
            if value.lstrip("-").isdigit():
                progress(min(max(int(value) / 1e6 / duration_s, 0.0), 1.0))

    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "warning", "-nostats"]
    try:
        code = run_streaming([*cmd, "-progress", "pipe:1", *args], on_line, check_cancel)
    except FileNotFoundError as e:
        raise MediaError("ffmpeg is not installed") from e
    if code != 0:
        raise MediaError(f"ffmpeg failed ({code}): " + "\n".join(tail))
