"""Documents shared by every pass: manifest.json, state.json, overrides.json."""

from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict

from .util import atomic_write_text


class Doc(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        atomic_write_text(path, self.model_dump_json(indent=2) + "\n")


class Disposition(StrEnum):
    KEPT = "kept-as-is"
    RESYNCED = "resynced"
    BASE = "used-as-base"
    REPLACED = "replaced"  # left out of the MKV: a new dub took its place
    DROPPED = "dropped"  # left out of the MKV: by request


TrackKind = Literal["video", "audio", "subtitle"]
TrackRole = Literal["main", "original", "dub", "commentary", "subtitle"]


class SyncReport(Doc):
    offset_ms: float = 0.0
    drift_ppm: float = 0.0
    confidence: float = 0.0  # 0..1
    method: str = ""  # "linear", "constant" or "piecewise"
    pieces: list[tuple[float, float]] = []  # piecewise: (from this second, offset in seconds)


class Track(Doc):
    """One track of the source file or of a sidecar."""

    id: str  # "e<stream>" for embedded tracks, "x<n>.<stream>" for sidecars
    kind: TrackKind
    role: TrackRole
    path: str  # absolute; the file to read
    stream: int
    codec: str
    language: str | None = None
    language_assumed: bool = False
    title: str = ""
    default: bool = False
    forced: bool = False
    hearing_impaired: bool = False
    channels: int = 0
    width: int = 0
    height: int = 0
    embedded: bool = True
    local_stream: int | None = None  # its stream in Manifest.local


class Manifest(Doc):
    episode_id: str
    source: str
    fingerprint: str
    sidecars: list[str] = []
    duration_s: float = 0.0
    has_attachments: bool = False
    # A copy of the source's audio and subtitles, so that a source on slow network storage is read
    # once. Relative to the episode directory. It begins at `local_start_s` of the episode.
    local: str | None = None
    local_start_s: float = 0.0
    tracks: list[Track] = []
    plan: list[str] = []


class ProducedTrack(Doc):
    """A new track made by a pass, to be muxed. `path` is relative to the episode directory."""

    kind: TrackKind
    path: str
    language: str | None = None
    title: str = ""


class TrackUpdate(Doc):
    """What a pass did to a manifest track. `path`, if set, replaces the media (stream 0).

    `shift_s` moves the track later (or earlier, when negative) without touching its media.
    """

    track_id: str
    disposition: Disposition | None = None
    path: str | None = None
    shift_s: float | None = None
    sync: SyncReport | None = None


class Flag(Doc):
    """Something for the exceptions queue. Flags never stop the run."""

    kind: str  # stable identifier, e.g. "low_sync_confidence", "mask_drift"
    message: str
    severity: Literal["info", "warning", "error"] = "warning"
    at_s: float | None = None  # position in the episode, for jumping to it


class PassResult(Doc):
    outputs: dict[str, str] = {}  # name -> path relative to the episode directory
    tracks: list[ProducedTrack] = []
    track_updates: list[TrackUpdate] = []
    metrics: dict[str, Any] = {}
    flags: list[Flag] = []


class PassStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    BLOCKED = "blocked"  # something it needs did not finish
    UNAVAILABLE = "unavailable"  # enabled, but this build has no implementation yet


class PassState(Doc):
    status: PassStatus = PassStatus.PENDING
    input_hash: str = ""
    output_hash: str = ""
    attempts: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    error: str = ""
    result: PassResult = PassResult()


class EpisodeState(Doc):
    passes: dict[str, PassState] = {}


class Overrides(Doc):
    """Track dispositions forced by a person. They outlive re-inventory."""

    tracks: dict[str, Literal["use-base", "resync-only", "drop"]] = {}
