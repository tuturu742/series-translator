"""Probe the source and its sidecars and write manifest.json."""

import codecs
from pathlib import Path

from .. import inbox, languages, media
from ..models import Flag, Manifest, PassResult, Track
from ..util import atomic_write_text, fingerprint_file, hash_json
from . import PassContext, PassError

VERSION = 1

_TEXT_SUBS = {".srt", ".ass", ".ssa", ".vtt"}


def decode_subtitle(data: bytes, language: str | None) -> tuple[str, str]:
    """Text and encoding. Old Russian subtitles are mostly cp1251, Western ones cp1252."""
    for bom, enc in (
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if data.startswith(bom):
            return data.decode(enc, "replace"), enc
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    if language is None:
        # In cp1251 Cyrillic letters are 0xC0-0xFF, so Russian text is mostly such bytes; in
        # Western text they are the occasional accented letter among ASCII ones.
        high = sum(b >= 0xC0 for b in data)
        ascii_letters = sum(chr(b).isalpha() for b in data if b < 0x80)
        language = "ru" if high > ascii_letters else "en"
    enc = "cp1251" if language == "ru" else "cp1252"
    return data.decode(enc, "replace"), enc


def _tracks(
    path: Path, info: dict, prefix: str, embedded: bool, hint: inbox.NameHints | None
) -> list[Track]:
    out = []
    for s in info.get("streams", []):
        kind = s.get("codec_type")
        if kind not in {"video", "audio", "subtitle"} or media.is_cover(s):
            continue
        if kind == "video" and not embedded:
            continue
        tags = {k.lower(): v for k, v in s.get("tags", {}).items()}
        disp = s.get("disposition", {})
        title = tags.get("title", "")
        commentary = (
            bool(disp.get("comment"))
            or "commentary" in title.lower()
            or bool(hint and hint.commentary)
        )
        role = {"video": "main", "subtitle": "subtitle"}.get(kind, "dub")
        if kind == "audio" and commentary:
            role = "commentary"
        out.append(
            Track(
                id=f"{prefix}{s['index']}",
                kind=kind,
                role=role,
                path=str(path),
                stream=s["index"],
                codec=s.get("codec_name", "unknown"),
                language=(hint.language if hint else None)
                or languages.normalize(tags.get("language")),
                title=title,
                default=bool(disp.get("default")),
                forced=bool(disp.get("forced")) or bool(hint and hint.forced),
                hearing_impaired=bool(disp.get("hearing_impaired"))
                or bool(hint and hint.hearing_impaired),
                channels=s.get("channels", 0),
                width=s.get("width", 0),
                height=s.get("height", 0),
                embedded=embedded,
            )
        )
    return out


def _mark_original(tracks: list[Track], source_lang: str) -> list[Flag]:
    """Pick the original audio: tagged with the source language, else the first untagged one."""
    audio = [t for t in tracks if t.kind == "audio" and t.role == "dub" and t.embedded]
    if not audio:
        return [Flag(kind="no_audio", message="the source has no audio track", severity="error")]
    tagged = [t for t in audio if t.language == source_lang]
    if tagged:
        tagged[0].role = "original"
        return []
    untagged = [t for t in audio if t.language is None]
    if untagged:
        untagged[0].role = "original"
        untagged[0].language = source_lang
        untagged[0].language_assumed = True
        if len(audio) == 1:
            return []
        msg = f"no audio is tagged {source_lang}; assumed it is stream {untagged[0].stream}"
        return [Flag(kind="assumed_original", message=msg)]
    found = ", ".join(sorted({t.language or "?" for t in audio}))
    msg = f"no {source_lang} audio; found only {found}"
    return [Flag(kind="no_source_audio", message=msg, severity="error")]


def run(ctx: PassContext) -> PassResult:
    src = ctx.inputs.source
    try:
        info = media.probe(src)
    except media.MediaError as e:
        raise PassError(str(e)) from e
    flags: list[Flag] = []
    tracks = _tracks(src, info, "e", True, None)
    if not any(t.kind == "video" for t in tracks):
        raise PassError(f"{src.name} has no video stream")
    if any(media.is_cover(s) for s in info["streams"]):
        flags.append(
            Flag(kind="cover_art", message="embedded cover art is not kept", severity="info")
        )
    for dup in ctx.inputs.duplicates:
        msg = f"ignored {dup.name}: same episode as {src.name}"
        flags.append(Flag(kind="duplicate_source", message=msg))

    outputs: dict[str, str] = {}
    prints = [fingerprint_file(src)]
    for n, side in enumerate(ctx.inputs.sidecars):
        ctx.check_cancel()
        prints.append(fingerprint_file(side))
        hint = inbox.hints(side.relative_to(ctx.series.inbox), src.stem)
        path = side
        if side.suffix.lower() in _TEXT_SUBS:
            text, enc = decode_subtitle(side.read_bytes(), hint.language)
            if enc != "utf-8":
                path = ctx.work / f"x{n}{side.suffix.lower()}"
                atomic_write_text(path, text)
                outputs[f"x{n}"] = ctx.rel(path)
                ctx.log(f"converted {side.name} from {enc} to UTF-8")
        try:
            found = _tracks(path, media.probe(path), f"x{n}.", False, hint)
        except media.MediaError as e:
            flags.append(Flag(kind="unreadable_sidecar", message=str(e)))
            continue
        if any(t.language is None for t in found):
            msg = f"{side.name}: unknown language; put a code in the name, such as .ru.srt"
            flags.append(Flag(kind="unknown_language", message=msg))
        tracks += found
    flags += _mark_original(tracks, ctx.config.series.source_lang)

    manifest = Manifest(
        episode_id=ctx.episode.id,
        source=str(src),
        fingerprint=hash_json(prints),
        sidecars=[str(s) for s in ctx.inputs.sidecars],
        duration_s=media.duration(info),
        has_attachments=any(s.get("codec_type") == "attachment" for s in info["streams"]),
        tracks=tracks,
    )
    manifest.save(ctx.episode.manifest)
    # Paths are left out, so that renaming or moving files does not repeat later passes.
    content = manifest.model_dump(exclude={"source": True, "sidecars": True, "plan": True})
    for t in content["tracks"]:
        del t["path"]
    source = [prints[0], [t for t in content["tracks"] if t["embedded"]]]
    counts = {k: sum(t.kind == k for t in tracks) for k in ("video", "audio", "subtitle")}
    return PassResult(
        outputs=outputs,
        metrics={"content": hash_json(content), "source": hash_json(source), **counts},
        flags=flags,
    )
