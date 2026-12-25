"""The pass chain, and the interface a pass implements.

A pass is a module `seriesdub.passes.<name>` with `VERSION: int` and
`run(ctx: PassContext) -> PassResult`. Adding that file is all it takes: the chain below
already knows its place. See docs/passes.md.
"""

import importlib
import importlib.util
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

from ..config import GlobalConfig, RuntimesConfig, SeriesConfig
from ..inbox import EpisodeInputs
from ..models import Manifest, Overrides, PassResult, Track, TrackUpdate
from ..paths import EpisodePaths, SeriesPaths


class PassError(Exception):
    """A failure that will repeat. `retryable=True` for one that may not (server restarting...)."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class PassSpec:
    name: str
    toggle: str | None  # the switch in [passes]; None: always on
    needs: tuple[str, ...] = ()  # blocked unless these finished
    uses: tuple[str, ...] = ()  # used when they finished, otherwise done without
    gpu: bool = False
    config: tuple[str, ...] = ()  # series.toml sections that change its result
    overrides: bool = False  # forced track dispositions change its result
    toggles: tuple[str, ...] = ()  # other switches in [passes] that change its result
    source_only: bool = False  # reads only the source file: a new sidecar does not repeat it


CHAIN: tuple[PassSpec, ...] = (
    PassSpec("inventory", None, config=("series",)),
    PassSpec("sync", "resync_existing", needs=("inventory",), overrides=True),
    PassSpec("video_clean", "video_cleanup", needs=("inventory",), gpu=True,
             config=("video_clean",), source_only=True),
    PassSpec("separate", "asr_and_diarize", needs=("inventory",), gpu=True,
             config=("series", "audio"), source_only=True),
    PassSpec("asr", "asr_and_diarize", needs=("separate",), uses=("sync",), gpu=True,
             config=("series", "audio"), overrides=True),
    PassSpec("diarize", "asr_and_diarize", needs=("asr",), gpu=True, config=("audio",)),
    PassSpec("wiki_index", "wiki_enrichment", config=("wiki",)),
    PassSpec("translate", "translate_subs", needs=("inventory",),
             uses=("sync", "asr", "diarize", "wiki_index"), gpu=True,
             config=("series", "wiki", "llm", "audio_policy", "subtitle_policy"),
             toggles=("dub_tts",), overrides=True),
    PassSpec("tts", "dub_tts", needs=("translate",), uses=("sync", "separate", "asr", "diarize"),
             gpu=True, config=("series", "audio_policy", "audio")),
    PassSpec("mux", "mux_mkv", needs=("inventory",),
             uses=("sync", "video_clean", "translate", "tts"),
             config=("series", "video_clean", "audio_policy", "mux"), overrides=True),
)  # fmt: skip
BY_NAME = {s.name: s for s in CHAIN}


def load(name: str) -> ModuleType | None:
    """The implementation, or None when this build has none yet."""
    if name in {
        "sync",
        "video_clean",
        "separate",
        "asr",
        "diarize",
        "wiki_index",
        "translate",
        "tts",
    }:
        from . import adapter

        return adapter
    full = f"{__name__}.{name}"
    return importlib.import_module(full) if importlib.util.find_spec(full) else None


@dataclass
class PassContext:
    spec: PassSpec
    series: SeriesPaths
    episode: EpisodePaths
    inputs: EpisodeInputs
    config: SeriesConfig
    global_config: GlobalConfig
    runtimes: RuntimesConfig
    overrides: Overrides
    results: dict[str, PassResult]  # finished passes among this one's needs and uses
    log: Callable[[str], None]
    progress: Callable[..., None]  # progress(fraction, message="")
    check_cancel: Callable[[], None]  # raises Cancelled; call it in long loops
    lease_fd: int | None = None  # set while the GPU is leased to this pass
    _manifest: Manifest | None = field(default=None, repr=False)

    @property
    def work(self) -> Path:
        """This pass's own folder. It survives retries, so partial work can be resumed."""
        d = self.episode.work / self.spec.name
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def manifest(self) -> Manifest:
        if self._manifest is None:
            self._manifest = Manifest.load(self.episode.manifest)
        return self._manifest

    def rel(self, path: Path) -> str:
        """The form in which PassResult stores paths."""
        return str(path.relative_to(self.episode.dir))

    def abs(self, relative: str) -> Path:
        return self.episode.dir / relative

    def updates(self) -> dict[str, TrackUpdate]:
        """What earlier passes did to each manifest track, merged in chain order."""
        out: dict[str, TrackUpdate] = {}
        for spec in CHAIN:
            for u in self.results.get(spec.name, PassResult()).track_updates:
                old = out.get(u.track_id, TrackUpdate(track_id=u.track_id))
                out[u.track_id] = old.model_copy(update=u.model_dump(exclude_none=True) | (
                    {"sync": u.sync} if u.sync else {}
                ))  # fmt: skip
        return out

    def media(self, track: Track) -> tuple[Path, int, float]:
        """File, stream and shift in seconds (see media.input_args) to read a track from.

        This is the version repaired by an earlier pass, else the local copy, else the original.
        """
        u = self.updates().get(track.id)
        if u and u.path:
            return self.abs(u.path), 0, 0.0
        shift = (u.shift_s if u else None) or 0.0
        if self.manifest.local and track.local_stream is not None:
            shift += self.manifest.local_start_s
            return self.abs(self.manifest.local), track.local_stream, shift
        return Path(track.path), track.stream, shift
