"""The on-disk layout from section 3 of the specification."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROOT = Path("/srv/seriesdub")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def check_name(name: str) -> str:
    """Slugs and episode ids become directory names, so keep them to one safe component."""
    if not _NAME.fullmatch(name):
        raise ValueError(f"not a valid name: {name!r} (letters, digits, '.', '_' and '-')")
    return name


@dataclass(frozen=True)
class EpisodePaths:
    dir: Path

    @property
    def id(self) -> str:
        return self.dir.name

    @property
    def state(self) -> Path:
        return self.dir / "state.json"

    @property
    def manifest(self) -> Path:
        return self.dir / "manifest.json"

    @property
    def overrides(self) -> Path:
        return self.dir / "overrides.json"

    @property
    def work(self) -> Path:
        return self.dir / "work"

    @property
    def output(self) -> Path:
        return self.dir / "out" / f"{self.id}.mkv"


@dataclass(frozen=True)
class SeriesPaths:
    dir: Path

    @property
    def slug(self) -> str:
        return self.dir.name

    @property
    def config(self) -> Path:
        return self.dir / "series.toml"

    @property
    def inbox(self) -> Path:
        return self.dir / "inbox"

    @property
    def kb(self) -> Path:
        return self.dir / "kb"

    @property
    def logs(self) -> Path:
        return self.dir / "logs"

    def episode(self, episode_id: str) -> EpisodePaths:
        return EpisodePaths(self.dir / "episodes" / check_name(episode_id))

    def create(self) -> None:
        for d in (
            self.inbox,
            self.logs,
            self.dir / "episodes",
            self.kb / "voices",
            self.kb / "video_masks",
            self.kb / "wiki" / "sources",
        ):
            d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Root:
    dir: Path

    @classmethod
    def locate(cls, explicit: str | Path | None = None) -> "Root":
        return cls(Path(explicit or os.environ.get("SERIESDUB_ROOT") or DEFAULT_ROOT).resolve())

    @property
    def global_config(self) -> Path:
        return self.dir / "config" / "global.toml"

    @property
    def runtimes(self) -> Path:
        return self.dir / "config" / "runtimes.toml"

    @property
    def run(self) -> Path:
        return self.dir / "run"

    @property
    def db(self) -> Path:
        return self.run / "jobs.sqlite"

    def series(self, slug: str) -> SeriesPaths:
        return SeriesPaths(self.dir / "series" / check_name(slug))

    def all_series(self) -> list[SeriesPaths]:
        return [SeriesPaths(p.parent) for p in sorted((self.dir / "series").glob("*/series.toml"))]
