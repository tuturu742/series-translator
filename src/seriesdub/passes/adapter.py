"""Translate orchestration records to worker inputs without mutating the source manifest."""

import json
from pathlib import Path
from urllib.error import HTTPError, URLError

from .. import knowledge, llm_server, runtime
from ..models import Flag, PassResult, ProducedTrack, TrackUpdate
from ..util import atomic_write_text
from . import PassContext, PassError

VERSION = 1


def _call(ctx: PassContext, profile: dict) -> dict:
    settings = runtime.load_runtimes(ctx.series.dir.parents[1] / "config/runtimes.toml")
    try:
        return runtime.run_stage_in_worker(
            ctx.spec.name,
            ctx.series.dir,
            ctx.inputs.source,
            ctx.episode.dir,
            profile,
            runtimes=settings,
            check_cancel=ctx.check_cancel,
            lease_fd=ctx.lease_fd,
            progress=ctx.progress,
            log=ctx.log,
            extra_inputs=ctx.inputs.sidecars,
            root=ctx.series.dir.parents[1],
        )
    except runtime.WorkerExecutionError as exc:
        raise PassError(str(exc), retryable=exc.retryable) from exc
    except HTTPError as exc:
        raise PassError(str(exc), retryable=500 <= exc.code < 600) from exc
    except (URLError, ConnectionError, TimeoutError) as exc:
        raise PassError(str(exc), retryable=True) from exc


def run(ctx: PassContext) -> PassResult:
    name = ctx.spec.name
    ep = ctx.episode
    ep.work.mkdir(exist_ok=True, parents=True)
    profile = ctx.config.model_dump(mode="json")
    profile.update(profile.pop("series"))
    profile["plan"] = [*ctx.results, name]
    manifest = ep.work / "worker-manifest.json"
    profile["_manifest"] = ctx.rel(manifest)
    tracks = []
    if name != "wiki_index":
        for track in ctx.manifest.tracks:
            item = track.model_dump(mode="json")
            item.update(
                type=track.kind,
                index=track.stream,
                language=track.language or "und",
                disposition={
                    "drop": "dropped",
                    "use-base": "used-as-base",
                    "resync-only": "resync-only",
                }.get(ctx.overrides.tracks.get(track.id), "kept-as-is"),
            )
            path, index, shift = ctx.media(track)
            item.update(path=str(path), index=index, shift_s=shift)
            tracks.append(item)
        atomic_write_text(
            manifest, json.dumps({"tracks": tracks, "duration": ctx.manifest.duration_s})
        )
    server = ctx.runtimes.llm_server
    if name == "translate" and server and any(knowledge.wanted(tracks, profile)):
        try:
            with llm_server.running(
                server, ctx.check_cancel, log=ctx.log, root=ctx.series.dir.parents[1]
            ) as endpoint:
                model_name = Path(server.model).expanduser().resolve().stem
                profile["llm"].update(endpoint=endpoint, model=model_name)
                report = _call(ctx, profile)
        except llm_server.ServerError as exc:
            raise PassError(str(exc)) from exc
    else:
        report = _call(ctx, profile)
    result = PassResult(metrics=report)
    for warning in report.get("warnings", []):
        fields = warning if isinstance(warning, dict) else {"message": str(warning)}
        result.flags.append(Flag.model_validate({"kind": name, **fields}))
    if name == "sync":
        for item in json.loads(manifest.read_text())["tracks"]:
            if "sync" in item:
                path = item.get("replacement")
                result.track_updates.append(
                    TrackUpdate(
                        track_id=item["id"],
                        sync=item["sync"],
                        disposition="resynced" if path or item.get("resync_s") else None,
                        shift_s=item.get("resync_s"),
                        path=ctx.rel(Path(path)) if path else None,
                    )
                )
    if name == "asr":
        result.outputs.update(segments="work/segments.json", bases="work/base_dubs.json")
    if name == "separate":
        for f in ("speech.wav", "accompaniment.wav"):
            if (ep.work / f).exists():
                result.outputs[f] = f"work/{f}"
    if name == "diarize":
        result.outputs["transcript"] = "work/transcript.json"
    if name == "video_clean":
        result.tracks.append(ProducedTrack(kind="video", path="work/video.mkv"))
    if name == "translate":
        for lang in report["targets"]:
            result.outputs[lang] = f"work/{lang}.json"
        for lang in report["subtitles"]:
            result.tracks.append(
                ProducedTrack(kind="subtitle", language=lang, path=f"work/generated/{lang}.srt")
            )
    if name == "tts":
        for lang in report["generated"]:
            result.tracks.append(
                ProducedTrack(kind="audio", language=lang, path=f"work/generated/{lang}.wav")
            )
    return result
