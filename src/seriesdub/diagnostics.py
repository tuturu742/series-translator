"""Debug diagnostic exports for SeriesDub (`seriesdub-dbg`).

Provides stdlib-only (+ ffmpeg/ffprobe) exports for:
- A/B(/C) video contact sheets (`raw` vs. `mask` vs. `cleaned`)
- VAD audio sync correlation curves (JSON, CSV, SVG, ASCII sparkline)
- Speaker similarity matrices (JSON, CSV, SVG heatmap, ASCII table)
  supporting both `episode/work/similarity.json` and `kb/voices/*/*.npy`.
"""

from __future__ import annotations

import ast
import csv
import html
import json
import math
import struct
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})
_NPY_MAGIC = b"\x93NUMPY"
_DTYPE_STRUCT: dict[str, tuple[str, int]] = {
    "e": ("e", 2),
    "f": ("f", 4),
    "d": ("d", 8),
    "i": ("i", 4),
    "q": ("q", 8),
    "f2": ("e", 2),
    "f4": ("f", 4),
    "f8": ("d", 8),
    "i4": ("i", 4),
    "i8": ("q", 8),
}


def _run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed (exit {proc.returncode}): {proc.stderr[-1500:]}")
    return proc.stdout


def _probe(path: Path) -> dict[str, Any]:
    out = _run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path.resolve()),
        ]
    )
    return json.loads(out)


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_npy_vector(path: Path) -> list[float]:
    """Read a numeric NumPy `.npy` file (v1.0/v2.0/v3.0) using Python stdlib only."""
    data = path.read_bytes()
    if len(data) < 10 or data[:6] != _NPY_MAGIC:
        raise ValueError(f"Not a valid .npy file: {path}")
    major, minor = data[6], data[7]
    if major == 1:
        header_len = struct.unpack("<H", data[8:10])[0]
        offset = 10
    elif major in (2, 3):
        header_len = struct.unpack("<I", data[8:12])[0]
        offset = 12
    else:
        raise ValueError(f"Unsupported .npy version {major}.{minor} in {path}")

    header_end = offset + header_len
    if header_end > len(data):
        raise ValueError(f"Truncated .npy header in {path}")

    header = ast.literal_eval(data[offset:header_end].decode("latin1").strip())
    descr = str(header["descr"])
    shape = header["shape"]
    if not isinstance(shape, tuple):
        raise ValueError(f"Invalid .npy shape in {path}: {shape!r}")

    endian = descr[0]
    type_key = descr[1:]
    if endian not in ("<", ">", "|", "=") or type_key not in _DTYPE_STRUCT:
        raise ValueError(f"Unsupported .npy dtype {descr!r} in {path}")

    fmt_char, itemsize = _DTYPE_STRUCT[type_key]
    struct_endian = ">" if endian == ">" else "<"
    count = math.prod(shape) if shape else 1
    payload = data[header_end:]
    expected_bytes = count * itemsize
    if len(payload) < expected_bytes:
        raise ValueError(
            f"Truncated .npy data in {path}: expected {expected_bytes} bytes, got {len(payload)}"
        )
    values = struct.unpack(f"{struct_endian}{count}{fmt_char}", payload[:expected_bytes])
    return [float(v) for v in values]


def write_npy_vector(path: Path, values: list[float]) -> Path:
    """Write a 1D float32 `.npy` v1.0 file using Python stdlib only."""
    header_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({len(values)},), }}"
    header_bytes = header_dict.encode("latin1")
    # Pad header so magic (6) + version (2) + len (2) + header is 64-byte aligned
    pad_len = (64 - ((10 + len(header_bytes) + 1) % 64)) % 64
    header = header_bytes + (b" " * pad_len) + b"\n"
    payload = struct.pack(f"<{len(values)}f", *[float(v) for v in values])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_NPY_MAGIC + bytes([1, 0]) + struct.pack("<H", len(header)) + header + payload)
    return path


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _extract_frame(
    source: Path,
    out_file: Path,
    timestamp: float,
    tile_width: int,
    tile_height: int,
    *,
    extra_vf: str | None = None,
) -> None:
    vf_parts = []
    if extra_vf:
        vf_parts.append(extra_vf)
    vf_parts.append(f"scale={tile_width}:{tile_height}:force_original_aspect_ratio=decrease")
    vf_parts.append(f"pad={tile_width}:{tile_height}:(ow-iw)/2:(oh-ih)/2:color=black")
    vf = ",".join(vf_parts)

    is_image = source.suffix.lower() in IMAGE_SUFFIXES
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
    if not is_image:
        cmd.extend(["-ss", f"{timestamp:.3f}"])
    cmd.extend(["-i", str(source.resolve()), "-frames:v", "1", "-vf", vf, str(out_file)])
    _run_cmd(cmd)


def export_contact_sheet(
    raw_video: Path,
    out_path: Path,
    *,
    mask_video: Path | None = None,
    cleaned_video: Path | None = None,
    timestamps: list[float] | None = None,
    num_frames: int = 4,
    tile_width: int = 320,
) -> dict[str, Any]:
    """Export an A/B(/C) video comparison contact sheet (`raw` vs `mask` vs `cleaned`).

    `mask_video` may be a video stream, a static mask image (e.g. `static_bug.png`),
    or a JSON bounding-box file (e.g. `logo_box.json` with `x, y, w, h`), in which
    case the bounding box is rendered over the raw frame using ffmpeg `drawbox`.
    """
    raw_p = raw_video.resolve()
    if not raw_p.is_file():
        raise FileNotFoundError(f"Raw video not found: {raw_p}")
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")
    if tile_width < 32:
        raise ValueError("tile_width must be >= 32")

    info = _probe(raw_p)
    vstream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise ValueError(f"No video stream found in {raw_p}")

    src_w = int(vstream["width"])
    src_h = int(vstream["height"])
    duration = float(info.get("format", {}).get("duration") or vstream.get("duration") or 0.0)
    tile_w = tile_width - (tile_width % 2)
    tile_h = max(2, round(tile_w * (src_h / src_w)))
    tile_h -= tile_h % 2

    if timestamps is not None:
        chosen_ts = [max(0.0, min(float(t), max(0.0, duration - 0.05))) for t in timestamps]
        if not chosen_ts:
            raise ValueError("timestamps list must not be empty")
    else:
        if duration <= 0.1:
            chosen_ts = [0.0]
        else:
            chosen_ts = [round(duration * (i + 1) / (num_frames + 1), 3) for i in range(num_frames)]

    columns = ["raw"]
    mask_box: dict[str, Any] | None = None
    mask_p: Path | None = None
    if mask_video is not None:
        mask_p = mask_video.resolve()
        if not mask_p.is_file():
            raise FileNotFoundError(f"Mask asset not found: {mask_p}")
        columns.append("mask")
        if mask_p.suffix.lower() == ".json":
            mask_box = json.loads(mask_p.read_text(encoding="utf-8"))

    cleaned_p: Path | None = None
    if cleaned_video is not None:
        cleaned_p = cleaned_video.resolve()
        if not cleaned_p.is_file():
            raise FileNotFoundError(f"Cleaned video not found: {cleaned_p}")
        columns.append("cleaned")

    out_p = out_path.resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=out_p.parent) as tmp:
        tmp_dir = Path(tmp)
        row_paths: list[Path] = []
        for idx, ts in enumerate(chosen_ts):
            col_paths: list[Path] = []
            raw_frame = tmp_dir / f"r{idx}_raw.png"
            _extract_frame(raw_p, raw_frame, ts, tile_w, tile_h)
            col_paths.append(raw_frame)

            if mask_p is not None:
                mask_frame = tmp_dir / f"r{idx}_mask.png"
                if mask_box is not None:
                    x = int(mask_box["x"])
                    y = int(mask_box["y"])
                    w = int(mask_box["w"])
                    h = int(mask_box["h"])
                    drawbox = f"drawbox=x={x}:y={y}:w={w}:h={h}:color=red@0.85:t=4"
                    _extract_frame(raw_p, mask_frame, ts, tile_w, tile_h, extra_vf=drawbox)
                else:
                    _extract_frame(mask_p, mask_frame, ts, tile_w, tile_h)
                col_paths.append(mask_frame)

            if cleaned_p is not None:
                clean_frame = tmp_dir / f"r{idx}_cleaned.png"
                _extract_frame(cleaned_p, clean_frame, ts, tile_w, tile_h)
                col_paths.append(clean_frame)

            row_out = tmp_dir / f"row_{idx}.png"
            if len(col_paths) == 1:
                row_paths.append(col_paths[0])
            else:
                hcmd = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
                for cp in col_paths:
                    hcmd.extend(["-i", str(cp)])
                hcmd.extend(
                    [
                        "-filter_complex",
                        f"hstack=inputs={len(col_paths)}",
                        str(row_out),
                    ]
                )
                _run_cmd(hcmd)
                row_paths.append(row_out)

        staged = tmp_dir / out_p.name
        if len(row_paths) == 1:
            _run_cmd(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(row_paths[0]),
                    str(staged),
                ]
            )
        else:
            vcmd = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
            for rp in row_paths:
                vcmd.extend(["-i", str(rp)])
            vcmd.extend(
                [
                    "-filter_complex",
                    f"vstack=inputs={len(row_paths)}",
                    str(staged),
                ]
            )
            _run_cmd(vcmd)
        staged.replace(out_p)

    return {
        "output": str(out_p),
        "columns": columns,
        "timestamps": chosen_ts,
        "tile_width": tile_w,
        "tile_height": tile_h,
        "width": tile_w * len(columns),
        "height": tile_h * len(chosen_ts),
        "frames_extracted": len(chosen_ts) * len(columns),
    }


def export_episode_contact_sheet(
    series: Path,
    episode: Path,
    out_path: Path,
    *,
    timestamps: list[float] | None = None,
    num_frames: int = 4,
    tile_width: int = 320,
) -> dict[str, Any]:
    """Auto-discover raw/mask/cleaned episode video assets and export a contact sheet."""
    manifest = _read_json(episode / "manifest.json", {}) or {}
    state = _read_json(episode / "state.json", {}) or {}
    source_str = manifest.get("source")
    if not source_str:
        raise FileNotFoundError(f"Episode manifest missing 'source': {episode / 'manifest.json'}")
    raw_video = Path(source_str)

    mask_dir = series / "kb" / "video_masks"
    mask_video: Path | None = None
    for candidate in ("logo_box.json", "static_bug.png", "mask.mkv", "mask.mp4"):
        p = mask_dir / candidate
        if p.is_file():
            mask_video = p
            break

    cleaned_video: Path | None = None
    cleaned_candidate = episode / "work" / "video.mkv"
    if cleaned_candidate.is_file():
        cleaned_video = cleaned_candidate
    else:
        vc_result = (state.get("passes", {}).get("video_clean") or {}).get("result") or {}
        for rel in (vc_result.get("outputs") or {}).values():
            p = episode / rel
            if p.is_file():
                cleaned_video = p
                break

    if timestamps is None:
        vc_result = (state.get("passes", {}).get("video_clean") or {}).get("result") or {}
        flagged_ts = [
            float(flag["at_s"])
            for flag in (vc_result.get("flags") or [])
            if isinstance(flag, dict) and flag.get("at_s") is not None
        ]
        if flagged_ts:
            timestamps = flagged_ts

    return export_contact_sheet(
        raw_video,
        out_path,
        mask_video=mask_video,
        cleaned_video=cleaned_video,
        timestamps=timestamps,
        num_frames=num_frames,
        tile_width=tile_width,
    )


def _decode_pcm_envelope(
    audio_path: Path, frame_ms: int = 50, sample_rate: int = 2000
) -> list[float]:
    """Decode audio file to RMS energy envelope per `frame_ms` window."""
    samples: list[int] = []
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                if wf.getsampwidth() == 2:
                    nch = wf.getnchannels()
                    rate = wf.getframerate()
                    raw = wf.readframes(wf.getnframes())
                    total_vals = len(raw) // 2
                    ints = struct.unpack(f"<{total_vals}h", raw)
                    if nch == 1:
                        mono = ints
                    else:
                        mono = [int(sum(ints[i : i + nch]) / nch) for i in range(0, len(ints), nch)]
                    step = max(1, round(rate * frame_ms / 1000.0))
                    envelope: list[float] = []
                    for i in range(0, len(mono), step):
                        chunk = mono[i : i + step]
                        if chunk:
                            rms = math.sqrt(sum(s * s for s in chunk) / len(chunk))
                            envelope.append(rms)
                    return envelope
        except (wave.Error, OSError):
            pass

    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(audio_path.resolve()),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed decoding {audio_path}: {proc.stderr.decode('utf-8', 'replace')[-1000:]}"
        )
    raw = proc.stdout
    count = len(raw) // 2
    samples = list(struct.unpack(f"<{count}h", raw[: count * 2]))
    step = max(1, round(sample_rate * frame_ms / 1000.0))
    envelope = []
    for i in range(0, len(samples), step):
        chunk = samples[i : i + step]
        if chunk:
            rms = math.sqrt(sum(s * s for s in chunk) / len(chunk))
            envelope.append(rms)
    return envelope


def _correlate_envelopes(
    ref: list[float], cand: list[float], max_lag: int
) -> list[tuple[int, float]]:
    """Normalized Pearson cross-correlation across lags in [-max_lag, +max_lag].

    Positive lag `k` means `cand` aligns with `ref` when `cand` is shifted later by `+k`
    frames (i.e. `cand[i - k] ~ ref[i]`, so adding `+k` offset aligns `cand` to `ref`).
    """
    n_ref = len(ref)
    n_cand = len(cand)
    if n_ref == 0 or n_cand == 0:
        return []
    curve: list[tuple[int, float]] = []
    for lag in range(-max_lag, max_lag + 1):
        # Match ref[i] with cand[i - lag]
        start = max(0, lag)
        end = min(n_ref, n_cand + lag)
        length = end - start
        if length < 4:
            curve.append((lag, 0.0))
            continue
        xs = ref[start:end]
        ys = cand[start - lag : end - lag]
        mean_x = sum(xs) / length
        mean_y = sum(ys) / length
        num = 0.0
        den_x = 0.0
        den_y = 0.0
        for x, y in zip(xs, ys, strict=True):
            dx = x - mean_x
            dy = y - mean_y
            num += dx * dy
            den_x += dx * dx
            den_y += dy * dy
        denom = math.sqrt(den_x * den_y)
        corr = num / denom if denom > 1e-12 else 0.0
        curve.append((lag, max(-1.0, min(1.0, corr))))
    return curve


def _sparkline(values: list[float], width: int = 48) -> str:
    if not values:
        return ""
    blocks = " ▁▂▃▄▅▆▇█"
    if len(values) > width:
        step = len(values) / width
        sampled = [
            max(values[int(i * step) : max(int(i * step) + 1, int((i + 1) * step))])
            for i in range(width)
        ]
    else:
        sampled = values
    lo = min(sampled)
    hi = max(sampled)
    span = hi - lo if hi > lo else 1.0
    return "".join(blocks[round((v - lo) / span * (len(blocks) - 1))] for v in sampled)


def _render_sync_svg(
    points: list[dict[str, float]],
    peak_offset_ms: float | None,
    peak_corr: float | None,
    title: str = "VAD Sync Cross-Correlation Curve",
) -> str:
    w, h = 760, 320
    pad_l, pad_r, pad_t, pad_b = 64, 28, 42, 46
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#111827"/>',
        f'<text x="{pad_l}" y="26" fill="#f9fafb" font-family="monospace" '
        f'font-size="14" font-weight="bold">{html.escape(title)}</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" '
        'fill="#1f2937" stroke="#374151" stroke-width="1"/>',
    ]

    if points:
        xs = [p["offset_ms"] for p in points]
        min_x, max_x = min(xs), max(xs)
        span_x = max_x - min_x if max_x > min_x else 1.0
        min_y, max_y = -0.25, 1.05
        span_y = max_y - min_y

        def sx(x: float) -> float:
            return pad_l + (x - min_x) / span_x * plot_w

        def sy(y: float) -> float:
            clamped = max(min_y, min(max_y, y))
            return pad_t + (1.0 - (clamped - min_y) / span_y) * plot_h

        # Zero axes
        y0 = sy(0.0)
        lines.append(
            f'<line x1="{pad_l}" y1="{y0:.1f}" x2="{pad_l + plot_w}" y2="{y0:.1f}" '
            'stroke="#4b5563" stroke-dasharray="4 4"/>'
        )
        if min_x <= 0.0 <= max_x:
            x0 = sx(0.0)
            lines.append(
                f'<line x1="{x0:.1f}" y1="{pad_t}" x2="{x0:.1f}" y2="{pad_t + plot_h}" '
                'stroke="#4b5563" stroke-dasharray="4 4"/>'
            )

        poly = " ".join(f"{sx(p['offset_ms']):.1f},{sy(p['correlation']):.1f}" for p in points)
        lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="{poly}"/>')

        if peak_offset_ms is not None and peak_corr is not None:
            px, py = sx(peak_offset_ms), sy(peak_corr)
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="#f59e0b"/>')
            label = f"peak {peak_offset_ms:+.0f} ms (r={peak_corr:.3f})"
            lines.append(
                f'<text x="{min(px + 8, w - 200):.1f}" y="{max(py - 8, pad_t + 16):.1f}" '
                f'fill="#fbbf24" font-family="monospace" font-size="12">{html.escape(label)}</text>'
            )

        lines.append(
            f'<text x="{pad_l}" y="{h - 14}" fill="#9ca3af" font-family="monospace" '
            f'font-size="11">{min_x:.0f} ms</text>'
        )
        lines.append(
            f'<text x="{pad_l + plot_w - 60}" y="{h - 14}" fill="#9ca3af" font-family="monospace" '
            f'font-size="11">{max_x:.0f} ms</text>'
        )
        lines.append(
            f'<text x="8" y="{sy(1.0):.1f}" fill="#9ca3af" font-family="monospace" '
            'font-size="11">1.0</text>'
        )
        lines.append(
            f'<text x="8" y="{y0:.1f}" fill="#9ca3af" font-family="monospace" '
            'font-size="11">0.0</text>'
        )
    else:
        lines.append(
            f'<text x="{pad_l + 20}" y="{pad_t + plot_h / 2:.1f}" fill="#9ca3af" '
            'font-family="monospace" font-size="13">'
            "No audio envelopes computed (manifest sync metrics exported in JSON)</text>"
        )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def export_vad_sync_curve(
    episode: Path,
    out_dir: Path,
    *,
    reference_wav: Path | None = None,
    target_wav: Path | None = None,
    max_offset_s: float = 5.0,
    frame_ms: int = 50,
) -> dict[str, Any]:
    """Export VAD sync correlation curves (JSON, CSV, SVG) and manifest sync metrics."""
    if frame_ms < 5:
        raise ValueError("frame_ms must be >= 5")
    if max_offset_s <= 0:
        raise ValueError("max_offset_s must be > 0")

    ep_p = episode.resolve()
    out_p = out_dir.resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    manifest = _read_json(ep_p / "manifest.json", {}) or {}
    state = _read_json(ep_p / "state.json", {}) or {}
    track_by_id = {str(t.get("id")): t for t in manifest.get("tracks", []) if isinstance(t, dict)}
    track_sync_reports: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for track in manifest.get("tracks", []):
        if "sync" in track or "offset_ms" in track:
            sync_info = track.get("sync") if isinstance(track.get("sync"), dict) else {}
            tid = str(track.get("id"))
            seen_ids.add(tid)
            track_sync_reports.append(
                {
                    "id": tid,
                    "type": track.get("type") or track.get("kind"),
                    "language": track.get("language"),
                    "disposition": track.get("disposition"),
                    "offset_ms": sync_info.get("offset_ms", track.get("offset_ms")),
                    "drift_ppm": sync_info.get("drift_ppm", track.get("drift_ppm")),
                    "confidence": sync_info.get("confidence", track.get("confidence")),
                    "replacement": track.get("replacement"),
                }
            )

    # Also read canonical PassResult.track_updates from state.json (models.py schema)
    sync_pass = (state.get("passes") or {}).get("sync") or {}
    sync_result = sync_pass.get("result") if isinstance(sync_pass, dict) else None
    if isinstance(sync_result, dict):
        for upd in sync_result.get("track_updates") or []:
            if not isinstance(upd, dict):
                continue
            tid = str(upd.get("track_id", ""))
            if not tid or tid in seen_ids:
                continue
            sync_info = upd.get("sync") if isinstance(upd.get("sync"), dict) else {}
            meta = track_by_id.get(tid, {})
            seen_ids.add(tid)
            track_sync_reports.append(
                {
                    "id": tid,
                    "type": meta.get("kind") or meta.get("type"),
                    "language": meta.get("language"),
                    "disposition": upd.get("disposition"),
                    "offset_ms": sync_info.get("offset_ms"),
                    "drift_ppm": sync_info.get("drift_ppm"),
                    "confidence": sync_info.get("confidence"),
                    "method": sync_info.get("method"),
                    "replacement": upd.get("path"),
                }
            )

    points: list[dict[str, float]] = []
    peak_offset_ms: float | None = None
    peak_correlation: float | None = None
    second_peak_margin: float | None = None
    estimated_drift_ppm: float | None = None

    if reference_wav is not None and target_wav is not None:
        ref_env = _decode_pcm_envelope(reference_wav.resolve(), frame_ms=frame_ms)
        cand_env = _decode_pcm_envelope(target_wav.resolve(), frame_ms=frame_ms)
        max_lag = max(1, round(max_offset_s * 1000.0 / frame_ms))
        raw_curve = _correlate_envelopes(ref_env, cand_env, max_lag)
        points = [
            {"offset_ms": round(lag * frame_ms, 2), "correlation": round(corr, 6)}
            for lag, corr in raw_curve
        ]
        if raw_curve:
            best_lag, best_corr = max(raw_curve, key=lambda item: (item[1], -abs(item[0])))
            peak_offset_ms = round(best_lag * frame_ms, 2)
            peak_correlation = round(best_corr, 6)
            excl_radius = max(1, round(500.0 / frame_ms))
            other_best = max(
                (c for lag, c in raw_curve if abs(lag - best_lag) > excl_radius),
                default=0.0,
            )
            second_peak_margin = round(best_corr - other_best, 6)

            # Estimate linear drift across halves if audio is >= 4 seconds
            min_frames = min(len(ref_env), len(cand_env))
            if min_frames >= max(20, int(4000 / frame_ms)):
                mid = min_frames // 2
                c1 = _correlate_envelopes(ref_env[:mid], cand_env[:mid], max_lag)
                c2 = _correlate_envelopes(ref_env[mid:], cand_env[mid:], max_lag)
                if c1 and c2:
                    lag1, _ = max(c1, key=lambda item: (item[1], -abs(item[0])))
                    lag2, _ = max(c2, key=lambda item: (item[1], -abs(item[0])))
                    span_ms = mid * frame_ms
                    if span_ms > 0:
                        estimated_drift_ppm = round(((lag2 - lag1) * frame_ms / span_ms) * 1e6, 2)

    spark = _sparkline([p["correlation"] for p in points])

    json_path = out_p / "vad_sync_curve.json"
    csv_path = out_p / "vad_sync_curve.csv"
    svg_path = out_p / "vad_sync_curve.svg"

    report: dict[str, Any] = {
        "episode": str(ep_p),
        "frame_ms": frame_ms,
        "max_offset_s": max_offset_s,
        "peak_offset_ms": peak_offset_ms,
        "peak_correlation": peak_correlation,
        "second_peak_margin": second_peak_margin,
        "estimated_drift_ppm": estimated_drift_ppm,
        "ascii_sparkline": spark,
        "tracks": track_sync_reports,
        "sync_pass_state": state.get("passes", {}).get("sync"),
        "points": points,
        "artifacts": {
            "json": str(json_path),
            "csv": str(csv_path),
            "svg": str(svg_path),
        },
    }

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["offset_ms", "correlation"])
        for pt in points:
            writer.writerow([pt["offset_ms"], pt["correlation"]])

    svg_path.write_text(
        _render_sync_svg(
            points,
            peak_offset_ms,
            peak_correlation,
            title=f"VAD Sync Curve — {ep_p.name}",
        ),
        encoding="utf-8",
    )
    return report


def _format_ascii_matrix(rows: list[str], cols: list[str], matrix: list[list[float]]) -> str:
    if not rows or not cols:
        return "(empty similarity matrix)"
    col_w = max(8, *(len(c) + 1 for c in cols))
    row_w = max(10, *(len(r) + 1 for r in rows))
    header = " " * row_w + "".join(f"{c:>{col_w}}" for c in cols)
    lines = [header]
    for r_label, r_vals in zip(rows, matrix, strict=True):
        cells = "".join(f"{v:>{col_w}.3f}" for v in r_vals)
        lines.append(f"{r_label:<{row_w}}{cells}")
    return "\n".join(lines)


def _heat_color(score: float, threshold: float) -> str:
    clamped = max(0.0, min(1.0, score))
    if clamped >= threshold:
        # Green-teal highlight for above-threshold match
        g = int(120 + 100 * ((clamped - threshold) / max(1e-6, 1.0 - threshold)))
        return f"rgb(24,{min(230, g)},110)"
    # Cool slate-blue scale below threshold
    b = int(60 + 120 * clamped)
    r = int(30 + 40 * clamped)
    g = int(41 + 50 * clamped)
    return f"rgb({r},{g},{b})"


def _render_similarity_svg(
    rows: list[str],
    cols: list[str],
    matrix: list[list[float]],
    threshold: float,
    title: str = "Speaker Similarity Matrix",
) -> str:
    cell_w, cell_h = 78, 36
    pad_l = max(110, max((len(r) for r in rows), default=8) * 8 + 24)
    pad_t = 76
    pad_r, pad_b = 24, 28
    w = pad_l + max(1, len(cols)) * cell_w + pad_r
    h = pad_t + max(1, len(rows)) * cell_h + pad_b

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#111827"/>',
        f'<text x="16" y="26" fill="#f9fafb" font-family="monospace" '
        f'font-size="14" font-weight="bold">{html.escape(title)}</text>',
        f'<text x="16" y="44" fill="#9ca3af" font-family="monospace" '
        f'font-size="11">match threshold: {threshold:.2f}</text>',
    ]

    if not rows or not cols:
        lines.append(
            f'<text x="16" y="{pad_t + 20}" fill="#9ca3af" font-family="monospace" '
            'font-size="12">No speaker similarity data available</text>'
        )
        lines.append("</svg>")
        return "\n".join(lines) + "\n"

    for c_idx, col in enumerate(cols):
        cx = pad_l + c_idx * cell_w + cell_w / 2
        lines.append(
            f'<text x="{cx:.1f}" y="{pad_t - 10}" text-anchor="middle" fill="#e5e7eb" '
            f'font-family="monospace" font-size="11">{html.escape(col[:10])}</text>'
        )

    for r_idx, row in enumerate(rows):
        ry = pad_t + r_idx * cell_h
        lines.append(
            f'<text x="{pad_l - 10}" y="{ry + cell_h / 2 + 4:.1f}" text-anchor="end" '
            f'fill="#e5e7eb" font-family="monospace" font-size="11">{html.escape(row)}</text>'
        )
        for c_idx, score in enumerate(matrix[r_idx]):
            cx = pad_l + c_idx * cell_w
            fill = _heat_color(score, threshold)
            stroke = "#fbbf24" if score >= threshold else "#1f2937"
            lines.append(
                f'<rect x="{cx}" y="{ry}" width="{cell_w - 2}" height="{cell_h - 2}" '
                f'rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
            )
            lines.append(
                f'<text x="{cx + (cell_w - 2) / 2:.1f}" y="{ry + (cell_h - 2) / 2 + 4:.1f}" '
                f'text-anchor="middle" fill="#f9fafb" font-family="monospace" '
                f'font-size="11">{score:.3f}</text>'
            )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def export_speaker_similarity(
    series: Path,
    out_dir: Path,
    *,
    episode: Path | None = None,
) -> dict[str, Any]:
    """Export speaker similarity matrices (JSON, CSV, SVG heatmap, ASCII table).

    Combines `series/kb/voices/manifest.json` + `<CHAR_ID>/embedding.npy` centroids
    and, when `episode` is supplied, `episode/work/similarity.json` emitted by diarize.
    """
    series_p = series.resolve()
    out_p = out_dir.resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    voices_dir = series_p / "kb" / "voices"
    voices_manifest = _read_json(voices_dir / "manifest.json", {}) or {}
    threshold = float(voices_manifest.get("speaker_match_threshold", 0.72))
    characters = voices_manifest.get("characters", {})

    # Load KB centroid embeddings if present
    kb_vectors: dict[str, list[float]] = {}
    char_names: dict[str, str] = {}
    for char_id, meta in sorted(characters.items()):
        if isinstance(meta, dict) and meta.get("name"):
            char_names[char_id] = str(meta["name"])
        npy_path = voices_dir / char_id / "embedding.npy"
        if npy_path.is_file():
            kb_vectors[char_id] = read_npy_vector(npy_path)
        elif isinstance(meta, dict) and isinstance(meta.get("embedding"), list):
            kb_vectors[char_id] = [float(v) for v in meta["embedding"]]

    kb_ids = sorted(kb_vectors.keys())
    kb_self_matrix = [
        [round(_cosine_similarity(kb_vectors[r], kb_vectors[c]), 6) for c in kb_ids] for r in kb_ids
    ]

    # Check episode diarization similarity.json (`{local_speaker: {char_id: score}}`)
    ep_sim_data: dict[str, dict[str, float]] = {}
    if episode is not None:
        raw_ep_sim = _read_json(episode.resolve() / "work" / "similarity.json", {})
        if isinstance(raw_ep_sim, dict):
            for spk, scores in raw_ep_sim.items():
                if isinstance(scores, dict):
                    ep_sim_data[str(spk)] = {str(k): float(v) for k, v in scores.items()}

    if ep_sim_data:
        mode = "episode_to_kb"
        rows = sorted(ep_sim_data.keys())
        col_set = set(kb_ids) | set(characters.keys())
        for scores in ep_sim_data.values():
            col_set.update(scores.keys())
        cols = sorted(col_set)
        matrix = [[round(float(ep_sim_data[r].get(c, 0.0)), 6) for c in cols] for r in rows]
    else:
        mode = "kb_self_similarity"
        rows = list(kb_ids)
        cols = list(kb_ids)
        matrix = kb_self_matrix

    best_matches: dict[str, dict[str, Any]] = {}
    ambiguous_pairs: list[dict[str, Any]] = []
    for r_idx, r_label in enumerate(rows):
        scored = [
            (cols[c_idx], matrix[r_idx][c_idx])
            for c_idx in range(len(cols))
            if not (mode == "kb_self_similarity" and cols[c_idx] == r_label)
        ]
        if not scored:
            continue
        scored.sort(key=lambda item: item[1], reverse=True)
        top_col, top_score = scored[0]
        best_matches[r_label] = {
            "match": top_col,
            "name": char_names.get(top_col, top_col),
            "score": top_score,
            "above_threshold": top_score >= threshold,
        }
        if len(scored) >= 2:
            second_col, second_score = scored[1]
            if top_score >= threshold and (top_score - second_score) <= 0.05:
                ambiguous_pairs.append(
                    {
                        "speaker": r_label,
                        "top": top_col,
                        "top_score": top_score,
                        "runner_up": second_col,
                        "runner_up_score": second_score,
                        "margin": round(top_score - second_score, 6),
                    }
                )

    ascii_table = _format_ascii_matrix(rows, cols, matrix)
    json_path = out_p / "speaker_similarity.json"
    csv_path = out_p / "speaker_similarity.csv"
    svg_path = out_p / "speaker_similarity.svg"

    report: dict[str, Any] = {
        "series": str(series_p),
        "episode": str(episode.resolve()) if episode is not None else None,
        "mode": mode,
        "threshold": threshold,
        "rows": rows,
        "cols": cols,
        "character_names": char_names,
        "matrix": matrix,
        "best_matches": best_matches,
        "ambiguous_pairs": ambiguous_pairs,
        "kb_self_similarity": {
            "ids": kb_ids,
            "matrix": kb_self_matrix,
        },
        "ascii_table": ascii_table,
        "artifacts": {
            "json": str(json_path),
            "csv": str(csv_path),
            "svg": str(svg_path),
        },
    }

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["speaker", *cols])
        for r_label, r_vals in zip(rows, matrix, strict=True):
            writer.writerow([r_label, *r_vals])

    title = (
        f"Speaker Similarity — {episode.name}"
        if episode is not None and ep_sim_data
        else f"KB Voice Similarity — {series_p.name}"
    )
    svg_path.write_text(
        _render_similarity_svg(rows, cols, matrix, threshold, title=title),
        encoding="utf-8",
    )
    return report
