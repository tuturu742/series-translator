"""Package the one multi-track MKV of an episode."""

from dataclasses import dataclass
from pathlib import Path

from .. import languages, media
from ..models import Disposition, Flag, PassResult, Track, TrackUpdate
from . import PassContext, PassError

VERSION = 1

_LOSSLESS_INSTEAD = {"pcm_bluray", "pcm_dvd"}  # Matroska has no mapping for these


@dataclass
class Item:
    kind: str
    path: Path
    stream: int
    codec: str
    language: str | None
    title: str
    source: str  # manifest track id, or the pass that made it
    forced: bool = False
    hearing_impaired: bool = False
    commentary: bool = False
    default: bool = False
    shift: float = 0.0


def _from_track(ctx: PassContext, t: Track, title: str | None = None) -> Item:
    update = ctx.updates().get(t.id)
    shift = 0.0
    codec = "copy"
    if update and update.path:
        path, stream = ctx.abs(update.path), 0
        if path.suffix == ".wav":
            codec = "flac"
    else:
        path, stream = Path(t.path), t.stream
        if update and update.shift_s:  # its own input; the local copy is quicker to read again
            path, stream, shift = ctx.media(t)
        if t.kind == "subtitle" and t.codec not in media.COPY_SUBTITLES:
            codec = "srt"
        elif t.codec in _LOSSLESS_INSTEAD:
            codec = "flac"
    return Item(
        t.kind,
        path,
        stream,
        codec,
        t.language,
        t.title if title is None else title,
        t.id,
        t.forced,
        t.hearing_impaired,
        t.role == "commentary",
        shift=shift,
    )


def plan(ctx: PassContext) -> tuple[list[Item], list[TrackUpdate]]:
    """Which tracks go into the file, in order, and which manifest tracks are left out."""
    cfg, man, updates = ctx.config, ctx.manifest, ctx.updates()
    made = {k: [] for k in ("video", "audio", "subtitle")}
    for name in ("video_clean", "translate", "tts"):
        for p in ctx.results[name].tracks if name in ctx.results else []:
            suffix = {"video": "cleaned", "audio": "AI dub", "subtitle": "AI"}[p.kind]
            title = p.title or f"{languages.display(p.language)} ({suffix})"
            title = "Cleaned" if p.kind == "video" and not p.title else title
            codec = cfg.mux.dub_codec if p.kind == "audio" else "copy"
            made[p.kind].append(Item(p.kind, ctx.abs(p.path), 0, codec, p.language, title, name))

    left_out: list[TrackUpdate] = []
    kept: list[Track] = []
    new_dubs = {i.language for i in made["audio"]}
    for t in man.tracks:
        forced = ctx.overrides.tracks.get(t.id)
        disposition = updates[t.id].disposition if t.id in updates else None
        if forced == "drop":
            disposition = Disposition.DROPPED
        elif cfg.audio_policy.overwrite_existing_dub and t.role == "dub" and t.language in new_dubs:
            disposition = Disposition.REPLACED
        if disposition in (Disposition.DROPPED, Disposition.REPLACED):
            left_out.append(TrackUpdate(track_id=t.id, disposition=disposition))
        else:
            kept.append(t)

    video = [t for t in kept if t.kind == "video"]
    items = list(made["video"])
    if not items:
        items = [_from_track(ctx, t) for t in video]
    elif cfg.video_clean.keep_original_video_track:
        items += [_from_track(ctx, t, "Original") for t in video]
    if not items:
        raise PassError("no video track left to package")

    for role in ("original", "dub", "commentary"):
        if role == "dub":
            order = {lang: n for n, lang in enumerate(cfg.series.target_langs)}
            items += sorted(made["audio"], key=lambda i: order.get(i.language, 99))
        items += [_from_track(ctx, t) for t in kept if t.role == role]
    items += made["subtitle"]
    items += [_from_track(ctx, t) for t in kept if t.kind == "subtitle"]
    _choose_defaults(ctx, items)
    return items, left_out


def _choose_defaults(ctx: PassContext, items: list[Item]) -> None:
    items[0].default = True
    audio = [i for i in items if i.kind == "audio"]
    want = ctx.config.mux.default_audio_lang
    if audio:
        pick = next((i for i in audio if i.language == want and not i.commentary), audio[0])
        pick.default = True
    want = ctx.config.mux.default_subtitle_lang
    subs = [i for i in items if i.kind == "subtitle"]
    if pick := next((i for i in subs if want and i.language == want and not i.forced), None):
        pick.default = True


def command(ctx: PassContext, items: list[Item], out: Path) -> list[str]:
    source = Path(ctx.manifest.source)
    # Input 0 is the source. A shifted track needs an input of its own.
    inputs = list(dict.fromkeys([(source, 0.0), *((i.path, i.shift) for i in items)]))
    args: list[str] = []
    for f, shift in inputs:
        if f.suffix.lower() == ".avi":
            args += ["-fflags", "+genpts"]
        args += media.input_args(f, shift)
    for i in items:
        args += ["-map", f"{inputs.index((i.path, i.shift))}:{i.stream}"]
    if ctx.manifest.has_attachments:  # fonts for styled subtitles
        args += ["-map", "0:t", "-c:t", "copy"]
    args += ["-map_metadata", "0", "-map_chapters", "0"]
    for n, i in enumerate(items):
        args += [f"-c:{n}", i.codec]
        if i.kind == "audio" and i.codec not in {"copy", "flac"}:
            args += [f"-b:{n}", ctx.config.mux.dub_bitrate]
        flags = {
            "default": i.default,
            "forced": i.forced,
            "hearing_impaired": i.hearing_impaired,
            "comment": i.commentary,
        }
        args += [
            f"-metadata:s:{n}", f"language={languages.matroska(i.language)}",
            f"-metadata:s:{n}", f"title={i.title}",
            f"-disposition:{n}", "+".join(k for k, on in flags.items() if on) or "0",
        ]  # fmt: skip
    return [*args, "-f", "matroska", str(out)]


def verify(ctx: PassContext, items: list[Item], out: Path) -> None:
    """Read the file back before it replaces an earlier good one."""
    info = media.probe(out)
    streams = [s for s in info["streams"] if not media.is_cover(s)]
    for kind in ("video", "audio", "subtitle"):
        want = sum(i.kind == kind for i in items)
        got = sum(s.get("codec_type") == kind for s in streams)
        if want != got:
            raise PassError(f"the packaged file has {got} {kind} tracks instead of {want}")
    if media.duration(info) < ctx.manifest.duration_s - 2:
        raise PassError(
            f"the packaged file is too short: {media.duration(info):.1f} s "
            f"instead of {ctx.manifest.duration_s:.1f} s"
        )


def run(ctx: PassContext) -> PassResult:
    items, left_out = plan(ctx)
    out = ctx.episode.output
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.partial.mkv")
    try:
        media.ffmpeg(
            command(ctx, items, tmp), ctx.manifest.duration_s, ctx.progress, ctx.check_cancel
        )
        verify(ctx, items, tmp)
        tmp.replace(out)
    except media.MediaError as e:
        raise PassError(str(e)) from e
    finally:
        tmp.unlink(missing_ok=True)
    have = {i.language for i in items if i.kind == "audio"}
    missing = [x for x in ctx.config.series.target_langs if x not in have]
    flags = []
    if missing and ctx.config.passes.dub_tts:
        msg = "packaged without a dub in " + ", ".join(languages.display(x) for x in missing)
        flags.append(Flag(kind="missing_dub", message=msg))
    layout = [
        {"kind": i.kind, "language": i.language, "title": i.title, "from": i.source} for i in items
    ]
    return PassResult(
        outputs={"mkv": ctx.rel(out)},
        track_updates=left_out,
        metrics={"layout": layout},
        flags=flags,
    )
