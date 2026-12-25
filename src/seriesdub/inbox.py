"""Find episodes and their sidecar files in a series inbox."""

import hashlib
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import languages

VIDEO = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".webm", ".ts", ".m2ts"}
AUDIO = {
    ".mka", ".ac3", ".eac3", ".dts", ".aac", ".m4a", ".mp3", ".flac", ".opus", ".ogg", ".wav",
}  # fmt: skip
SUBTITLE = {".srt", ".ass", ".ssa", ".vtt", ".sup", ".idx"}

_SXXEYY = re.compile(r"(?<![a-z0-9])s(\d{1,2})[ ._-]?e(\d{1,3})(?:-?e(\d{1,3}))?(?!\d)", re.I)
_NXMM = re.compile(r"(?<!\d)(\d{1,2})x(\d{2,3})(?!\d)", re.I)
_ABSOLUTE = re.compile(r"[\s_]-[\s_](\d{2,3})(?=v\d|[\s_.\[(]|$)", re.I)


def episode_id(stem: str) -> str | None:
    """S01E02 from the usual naming schemes; a bare anime-style " - 02" counts as season 1."""
    if m := _SXXEYY.search(stem):
        base = f"S{int(m[1]):02d}E{int(m[2]):02d}"
        return base + (f"E{int(m[3]):02d}" if m[3] else "")
    if m := _NXMM.search(stem):
        return f"S{int(m[1]):02d}E{int(m[2]):02d}"
    if m := _ABSOLUTE.search(stem):
        return f"S01E{int(m[1]):02d}"
    return None


def fallback_id(stem: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", stem).strip("-")
    digest = hashlib.sha256(stem.encode("utf-8", "surrogateescape")).hexdigest()[:8]
    return f"{slug[:60]}-{digest}" if slug else f"ep-{digest}"


@dataclass(frozen=True)
class NameHints:
    language: str | None
    forced: bool
    hearing_impaired: bool
    commentary: bool


def hints(relative: Path, episode_stem: str = "") -> NameHints:
    """Read language and flags from a sidecar's name, or from its folders ("Subs/ru/...").

    Text shared with the episode's own name is ignored, so the title "The Russian Doll"
    does not mark every track beside it as Russian.
    """
    stem = relative.stem
    if episode_stem and stem.lower().startswith(episode_stem.lower()):
        stem = stem[len(episode_stem) :]
    elif m := _SXXEYY.search(stem) or _NXMM.search(stem):
        stem = stem[m.end() :]
    own = [t for t in re.split(r"[^\w]+|_", stem.lower()) if t]
    folders = [t for p in relative.parts[:-1] for t in re.split(r"[^\w]+|_", p.lower()) if t]
    found = [c for t in [*folders, *own] if (c := languages.known(t))]
    tokens = set(own)
    return NameHints(
        language=found[-1] if found else None,
        forced="forced" in tokens,
        hearing_impaired=bool(tokens & {"sdh", "cc", "hi"}),
        commentary="commentary" in tokens,
    )


@dataclass
class EpisodeInputs:
    episode_id: str
    source: Path
    sidecars: list[Path] = field(default_factory=list)
    override: Path | None = None
    duplicates: list[Path] = field(default_factory=list)

    def files(self) -> list[Path]:
        return [self.source, *self.sidecars, *([self.override] if self.override else [])]


@dataclass
class InboxScan:
    episodes: dict[str, EpisodeInputs] = field(default_factory=dict)
    unsettled: list[str] = field(default_factory=list)  # still being copied; look again later
    orphans: list[Path] = field(default_factory=list)  # sidecars without a video


def scan(inbox: Path, settle_s: float = 0.0) -> InboxScan:
    files: list[Path] = []
    for folder, dirs, names in os.walk(inbox, followlinks=True):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        files += [Path(folder) / n for n in sorted(names) if not n.startswith(".")]

    out = InboxScan()
    for f in (f for f in files if f.suffix.lower() in VIDEO):
        eid = episode_id(f.stem) or fallback_id(f.stem)
        if eid in out.episodes:
            out.episodes[eid].duplicates.append(f)
        else:
            out.episodes[eid] = EpisodeInputs(eid, f)

    by_stem = sorted(out.episodes.values(), key=lambda e: -len(e.source.stem))
    for f in files:
        suffix = f.suffix.lower()
        if suffix not in AUDIO | SUBTITLE | {".toml"}:
            continue
        ep = out.episodes.get(episode_id(f.stem) or "") or next(
            (e for e in by_stem if f.stem.lower().startswith(e.source.stem.lower())), None
        )
        if ep is None:
            out.orphans.append(f)
        elif suffix == ".toml":
            ep.override = f
        else:
            ep.sidecars.append(f)

    now = time.time()
    for eid, ep in list(out.episodes.items()):
        try:
            newest = max(f.stat().st_mtime for f in ep.files())
        except FileNotFoundError:  # moved away, or a dangling link
            newest = now
        if settle_s and now - newest < settle_s:
            out.unsettled.append(eid)
            del out.episodes[eid]
    return out
