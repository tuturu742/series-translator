"""FFmpeg workers accepting JSON-compatible configuration and reports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import inbox, languages
from .media import MediaError, duration, ffmpeg, probe
from .util import atomic_write_text


def _render(path, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        output = Path(temp) / path.name
        try:
            ffmpeg(["-xerror", *map(str, args), str(output)])
            streams = probe(output)["streams"]
        except MediaError as exc:
            raise RuntimeError(str(exc)) from exc
        if not any(s["codec_type"] == "video" for s in streams):
            raise ValueError(f"No video in {path.name}")
        output.replace(path)
    return len(streams)


def _main_video(tracks):
    for track in tracks:
        if (
            track.get("type", track.get("kind")) == "video"
            and not track.get("flags", {}).get("attached_pic")
            and track.get("disposition") != "dropped"
        ):
            return track
    raise ValueError("No usable video stream")


def video_clean(series, source, episode, config):
    opts = config.get("video_clean", {})
    track = _main_video(
        json.loads((episode / config.get("_manifest", "manifest.json")).read_text())["tracks"]
    )
    index = track.get("index", track.get("stream"))
    stream = probe(source)["streams"][index]
    width, height = stream["width"], stream["height"]
    filters = []
    warnings = []
    if opts.get("remove_logo"):
        mask = series / "kb/video_masks/logo_box.json"
        if mask.exists():
            box = json.loads(mask.read_text())
            x, y, w, h = (int(box[k]) for k in ("x", "y", "w", "h"))
            if (
                min(x, y, w, h) > 0
                and x + w < width
                and y + h < height
                and [width, height] == box.get("resolution")
                and w * h * 100 <= width * height * opts.get("max_mask_area_pct", 3.5)
            ):
                filters.append(f"delogo={x}:{y}:{w}:{h}")
            else:
                warnings.append("flagged:mask_drift")
        else:
            warnings.append("flagged:missing_mask")
    if opts.get("crop"):
        x, y, w, h = map(int, opts["crop"])
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            raise ValueError("Crop exceeds video bounds")
        filters.append(f"crop={w}:{h}:{x}:{y}")
    if opts.get("deblock"):
        filters.append("deblock=weak")
    if opts.get("denoise", True):
        filters.append("hqdn3d=2:1.5:3:2.25")
    target = int(opts.get("target_height", 0))
    if target:
        if target < 2 or target % 2:
            raise ValueError("target_height must be positive and even")
        filters.append(f"scale=-2:{target}:flags=lanczos")
    args = ["-i", source, "-map", f"0:{index}", "-map_chapters", "-1"]
    if filters:
        args += ["-vf", ",".join(filters), "-c:v", "libx264", "-crf", "17"]
        if opts.get("preserve_color_metadata", True):
            for key, flag in (
                ("color_space", "-colorspace"),
                ("color_range", "-color_range"),
                ("color_transfer", "-color_trc"),
                ("color_primaries", "-color_primaries"),
            ):
                if stream.get(key) and stream[key] != "unknown":
                    args += [flag, stream[key]]
    else:
        args += ["-c", "copy"]
    _render(episode / "work/video.mkv", args)
    return {
        "video": "scaled" if target else "cleaned" if filters else "copy",
        "warnings": warnings,
        "filters": filters,
    }


def sidecars(source: Path) -> list[Path]:
    return sorted(
        p
        for p in source.parent.iterdir()
        if p.name.startswith(source.stem + ".")
        and p.suffix.lower() in inbox.AUDIO | inbox.SUBTITLE
        and p.is_file()
    )


def inventory(series, source, episode, config):
    source = source.resolve()
    tracks = []
    manifest = {"source": str(source), "plan": config.get("plan", []), "tracks": tracks}
    for path in [source, *sidecars(source)]:
        embedded = path == source
        info = probe(path)
        if embedded:
            manifest["duration"] = duration(info)
        hint = inbox.hints(Path(path.name), source.stem).language
        for s in info["streams"]:
            kind = s["codec_type"]
            if kind not in ("audio", "subtitle") and not (
                embedded and kind in ("video", "attachment")
            ):
                continue
            tags = {k.lower(): v for k, v in s.get("tags", {}).items()}
            lang = languages.normalize(tags.get("language")) or hint or "und"
            if (
                lang == "und"
                and embedded
                and kind == "audio"
                and not any(t["type"] == kind for t in tracks)
            ):
                lang = config.get("source_lang", "und")
            tracks.append(
                dict(
                    id=str(len(tracks)),
                    path=str(path),
                    embedded=embedded,
                    index=s["index"],
                    type=kind,
                    codec=s.get("codec_name"),
                    language=lang,
                    flags=s.get("disposition", {}),
                    title=tags.get("title", ""),
                    disposition="kept-as-is",
                )
            )
    for key, value in (
        ("use_base", "used-as-base"),
        ("resync_only", "resync-only"),
        ("drop_track", "dropped"),
    ):
        ids = config.get(key) or []
        for i in ids if isinstance(ids, list) else [ids]:
            track = next((t for t in tracks if t["id"] == str(i)), None)
            if not track or track["disposition"] != "kept-as-is":
                raise ValueError(f"Unknown or conflicting track id {i}")
            track["disposition"] = value
    _main_video(tracks)
    atomic_write_text(
        episode / config.get("_manifest", "manifest.json"),
        json.dumps(manifest, indent=2, ensure_ascii=False),
    )
    return {"tracks": len(tracks), "duration": manifest["duration"]}


def _generated(episode, config):
    for path in sorted((episode / "work/generated").glob("*")):
        stage = {".srt": "translate", ".wav": "tts"}.get(path.suffix)
        if not stage or stage not in config.get("plan", [stage]):
            continue
        if path.stem not in config.get("target_langs", languages.NAMES):
            continue
        yield dict(
            path=str(path.resolve()),
            index=0,
            type="audio" if stage == "tts" else "subtitle",
            flags={},
            language=path.stem,
            title=f"SeriesDub {path.stem}",
            codec=None,
        )


def mux(series, source, episode, config):
    manifest = json.loads((episode / config.get("_manifest", "manifest.json")).read_text())
    tracks = manifest["tracks"]
    primary = _main_video(tracks)
    extra = list(_generated(episode, config))
    new_dubs = {t["language"] for t in extra if t["type"] == "audio"}
    overwrite = config.get("audio_policy", {}).get("overwrite_existing_dub", False)
    clean = "video_clean" in config.get("plan", manifest.get("plan", []))
    keep = config.get("video_clean", {}).get("keep_original_video_track", False)
    output = []
    for track in tracks:
        if track["disposition"] == "dropped":
            continue
        if (
            overwrite
            and track["type"] == "audio"
            and track["language"] in new_dubs
            and track["language"] != config.get("source_lang")
        ):
            continue
        if track is primary and clean:
            output.append(dict(track, replacement=str((episode / "work/video.mkv").resolve())))
            if not keep:
                continue
            track = dict(track, flags=dict(track["flags"], default=0), title="Original video")
        output.append(track)
    inputs = {str(source.resolve()): 0}
    args = ["-map_metadata", "0", "-map_chapters", "0", "-c", "copy"]
    opts = config.get("mux", {})
    combined = output + extra
    defaults = {}
    for kind in ("audio", "subtitle"):
        key = f"default_{kind}_lang"
        if key in opts:
            lang = opts[key] or (config.get("source_lang") if kind == "audio" else None)
            candidates = [i for i, t in enumerate(combined) if t["type"] == kind]
            fallback = candidates[0] if candidates and kind == "audio" else None
            defaults[kind] = next(
                (i for i in candidates if combined[i]["language"] == lang), fallback
            )
    for i, t in enumerate(combined):
        path = t.get("replacement") or t["path"]
        number = inputs.setdefault(path, len(inputs))
        index = 0 if t.get("replacement") else t["index"]
        args += ["-map", f"{number}:{index}"]
        if t["type"] == "attachment":
            continue
        if t["codec"] in ("mov_text", "text") and not t.get("replacement"):
            args += [f"-c:{i}", "srt"]
        if i >= len(output) and t["type"] == "audio" and "dub_codec" in opts:
            codec = opts["dub_codec"]
            if codec not in ("aac", "libopus", "eac3", "flac"):
                raise ValueError(f"Unsupported audio codec {codec}")
            args += [f"-c:{i}", codec]
            if codec != "flac":
                args += [f"-b:{i}", opts.get("dub_bitrate", "192k")]
        lang = t["language"]
        if lang != "und":
            args += [f"-metadata:s:{i}", f"language={languages.matroska(lang)}"]
        if t["title"]:
            args += [f"-metadata:s:{i}", f"title={t['title']}"]
        dispositions = t["flags"].copy()
        if t["type"] in defaults:
            dispositions["default"] = defaults[t["type"]] == i
        flags = "+".join(k for k, v in dispositions.items() if v)
        args += [f"-disposition:{i}", flags or "0"]
    path = episode / "out" / f"{episode.name}.mkv"
    count = _render(path, [arg for p in inputs for arg in ("-i", p)] + args)
    return {"output": str(path), "tracks": count, "size_bytes": path.stat().st_size}
