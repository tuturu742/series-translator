"""Loading and validation of global.toml, runtimes.toml, series.toml and per-file overrides."""

import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Lang = Literal["en", "ru", "sv"]


class ConfigError(Exception):
    pass


class _Section(BaseModel):
    # A misspelled key must be an error: in an unattended run nobody would notice it being ignored.
    model_config = ConfigDict(extra="forbid")


class SeriesInfo(_Section):
    title: str = ""
    source_lang: Lang = "en"
    target_langs: list[Lang] = ["ru", "sv"]

    @model_validator(mode="after")
    def _check(self):
        if self.source_lang in self.target_langs:
            raise ValueError("target_langs must not contain source_lang")
        if len(set(self.target_langs)) != len(self.target_langs):
            raise ValueError("target_langs has duplicates")
        return self


class PassToggles(_Section):
    resync_existing: bool = True
    video_cleanup: bool = False
    asr_and_diarize: bool = True
    wiki_enrichment: bool = True
    translate_subs: bool = True
    dub_tts: bool = True
    mux_mkv: bool = True


class WikiConfig(_Section):
    enabled: bool = True
    languages: list[Lang] = ["en", "ru", "sv"]
    seed_glossary: bool = True
    spoiler_guard: Literal["off", "warn_only", "strict_season"] = "warn_only"
    prefer_episode_canon_on_conflict: bool = True


class VideoCleanConfig(_Section):
    crop: tuple[int, int, int, int] | None = None
    denoise: bool = True
    deblock: bool = False
    remove_logo: bool = False
    enabled: bool = False
    mode: Literal["restore_only", "clean_and_scale", "full_unattended"] = "restore_only"
    target_height: int = Field(0, ge=0)
    preserve_color_metadata: bool = True
    allow_temporal_inpaint: bool = False
    max_mask_area_pct: float = Field(3.5, ge=0, le=100)
    require_series_mask_for_logos: bool = True
    keep_original_video_track: bool = False


class AudioPolicy(_Section):
    overwrite_existing_dub: bool = False
    max_tts_tempo_stretch: float = Field(1.15, ge=1.0, le=2.0)
    duck_accompaniment: bool = True


class SubtitlePolicy(_Section):
    overwrite_existing: bool = False  # True: also make new ones where the file already has some


class MuxConfig(_Section):
    dub_codec: Literal["aac", "libopus", "eac3", "flac"] = "aac"
    dub_bitrate: str = "192k"
    default_audio_lang: Lang | None = None  # None: the original track
    default_subtitle_lang: Lang | None = None  # None: no subtitle on by default


class ModelConfig(_Section):
    endpoint: str = "http://127.0.0.1:8080/v1/chat/completions"
    model: str = "local"
    timeout: int = Field(180, gt=0)
    batch_size: int = Field(16, gt=0)


class AudioConfig(_Section):
    demucs: bool = True
    demucs_command: list[str] = ["demucs"]
    whisperx: list[str] = ["whisperx"]
    embedding_command: list[str] = []
    tts_command: list[str] = []
    # Which built-in voice model speaks a language; Chatterbox where none is named.
    tts_models: dict[Literal["en", "ru", "sv"], Literal["chatterbox", "voxcpm2"]] = {}
    preview_espeak: bool = False
    spelling: dict[str, str] = {}  # misheard name = the right one


class SeriesConfig(_Section):
    audio: AudioConfig = AudioConfig()
    llm: ModelConfig = ModelConfig()
    series: SeriesInfo = SeriesInfo()
    passes: PassToggles = PassToggles()
    wiki: WikiConfig = WikiConfig()
    video_clean: VideoCleanConfig = VideoCleanConfig()
    audio_policy: AudioPolicy = AudioPolicy()
    subtitle_policy: SubtitlePolicy = SubtitlePolicy()
    mux: MuxConfig = MuxConfig()

    @model_validator(mode="after")
    def _reconcile_switches(self):
        """Wiki and video cleanup each have two switches; one set alone decides for both."""
        for toggle, section in (
            ("wiki_enrichment", self.wiki),
            ("video_cleanup", self.video_clean),
        ):
            name = "wiki" if section is self.wiki else "video_clean"
            by_pass = toggle in self.passes.model_fields_set
            by_section = "enabled" in section.model_fields_set
            a, b = getattr(self.passes, toggle), section.enabled
            if by_pass and by_section and a != b:
                raise ValueError(f"passes.{toggle} = {a} contradicts {name}.enabled = {b}")
            value = a if by_pass else b
            # Assign without marking as set: validation must give the same result when repeated.
            self.passes.__dict__[toggle] = value
            section.__dict__["enabled"] = value
        return self


class HardwareConfig(_Section):
    gpu_lease_timeout_s: float = Field(6 * 3600, gt=0)


class OrchestratorConfig(_Section):
    max_retries: int = Field(2, ge=0)
    retry_delay_s: float = Field(5.0, ge=0)
    scan_interval_s: float = Field(15.0, gt=0)
    inbox_settle_s: float = Field(20.0, ge=0)  # ignore files modified more recently than this


class TuiConfig(_Section):
    refresh_s: float = Field(1.0, gt=0)


class GlobalConfig(_Section):
    hardware: HardwareConfig = HardwareConfig()
    orchestrator: OrchestratorConfig = OrchestratorConfig()
    tui: TuiConfig = TuiConfig()
    defaults: dict[str, Any] = {}  # partial series.toml, applied beneath every series

    @model_validator(mode="after")
    def _check_defaults(self):
        SeriesConfig.model_validate(self.defaults)
        return self


class WorkerRuntime(_Section):
    """How to start one worker. The path of its request.json is appended to `command`."""

    kind: Literal["container", "command"] = "command"
    command: list[str] = []
    image: str = ""
    devices: list[str] = []  # e.g. ["/dev/kfd", "/dev/dri"]
    env: dict[str, str] = {}
    mounts: list[str] = []  # extra podman -v values, e.g. model caches
    network: str = "none"
    timeout_s: float = Field(6 * 3600, gt=0)

    @model_validator(mode="after")
    def _check(self):
        if self.kind == "container" and not self.image:
            raise ValueError("a container worker needs an image")
        if self.kind == "command" and not self.command:
            raise ValueError("a command worker needs a command")
        return self


class LlmServer(_Section):
    """Start llama.cpp for the translation pass. Without this section, llm.endpoint is used."""

    model: str  # path of the .gguf file; the first one of a split model
    image: str = "ghcr.io/ggml-org/llama.cpp:server-vulkan"
    devices: list[str] = ["/dev/dri"]
    context: int = Field(16384, ge=2048)
    extra_args: list[str] = []
    start_timeout_s: float = Field(600, gt=0)


class RuntimesConfig(_Section):
    llm_server: LlmServer | None = None
    workers: dict[str, WorkerRuntime] = {}


def read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ConfigError(f"{path}: {e}") from e
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e.strerror}") from e


def merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def _validate[M: BaseModel](model: type[M], data: dict[str, Any], where: str) -> M:
    try:
        return model.model_validate(data)
    except ValidationError as e:
        lines = [f"{'.'.join(map(str, x['loc'])) or 'file'}: {x['msg']}" for x in e.errors()]
        raise ConfigError(f"{where}: " + "; ".join(lines)) from e


def load_global(path: Path) -> GlobalConfig:
    return _validate(GlobalConfig, read_toml(path) if path.exists() else {}, str(path))


def load_runtimes(path: Path) -> RuntimesConfig:
    return _validate(RuntimesConfig, read_toml(path) if path.exists() else {}, str(path))


def load_series(path: Path, defaults: dict[str, Any], override: Path | None = None) -> SeriesConfig:
    """Global defaults, then series.toml, then the per-file override; later layers win."""
    data = merge(defaults, read_toml(path))
    where = str(path)
    if override is not None:
        extra = read_toml(override)
        if {"audio", "llm"} & extra.keys():
            raise ConfigError("Configure audio commands and model endpoints in series.toml only")
        data = merge(data, extra)
        where += f" + {override.name}"
    return _validate(SeriesConfig, data, where)
