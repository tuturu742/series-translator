import re
import subprocess
import threading
import types

import pytest
from conftest import OFF, ffmpeg, make_audio, make_video

from seriesdub import media, passes
from seriesdub.cli import main
from seriesdub.models import EpisodeState, Manifest, PassResult, ProducedTrack, TrackUpdate
from seriesdub.orchestrator import AlreadyRunning, Orchestrator
from seriesdub.passes import PassError


def state(series, ep="S01E01"):
    return EpisodeState.load(series.episode(ep).state).passes


def streams(series, ep="S01E01"):
    info = media.probe(series.episode(ep).output)
    return [
        (s["codec_type"], s.get("tags", {}).get("language"), s["disposition"]["default"])
        for s in info["streams"]
    ]


@pytest.fixture
def fake(monkeypatch):
    """Install stand-in passes; returns the list of passes that ran."""
    ran = []

    def install(name, run, version=1):
        def wrapped(ctx):
            ran.append(name)
            return run(ctx)

        module = types.SimpleNamespace(VERSION=version, run=wrapped)
        real = passes.load
        monkeypatch.setattr(passes, "load", lambda n: module if n == name else real(n))

    install.ran = ran
    return install


def dub(ctx):
    make_audio(ctx.work / "ru.wav")
    return PassResult(
        tracks=[ProducedTrack(kind="audio", path=ctx.rel(ctx.work / "ru.wav"), language="ru")]
    )


def test_mux_end_to_end(orch, series):
    make_video(series.inbox / "Show.S01E01.mp4", [("eng", ""), ("rus", "Old dub")], srt="Hi")
    text = "1\n00:00:00,500 --> 00:00:01,500\nПривет\n"
    (series.inbox / "Show.S01E01.ru.forced.srt").write_bytes(text.encode("cp1251"))
    make_audio(series.inbox / "Show.S01E01.sv.mka")

    assert orch.run_once() == {"show/S01E01": "done"}
    assert streams(series) == [
        ("video", None, 1),
        ("audio", "eng", 1),
        ("audio", "rus", 0),
        ("audio", "swe", 0),
        ("subtitle", "eng", 0),
        ("subtitle", "rus", 0),
    ]
    info = media.probe(series.episode("S01E01").output)
    assert info["streams"][-1]["disposition"]["forced"] == 1
    man = Manifest.load(series.episode("S01E01").manifest)
    assert man.plan == ["inventory", "mux"]
    assert [t.role for t in man.tracks if t.kind == "audio"] == ["original", "dub", "dub"]


def test_second_run_repeats_nothing(orch, series):
    make_video(series.inbox / "S01E01.mkv")
    orch.run_once()
    before = state(series)["mux"]
    orch.run_once()
    assert state(series)["mux"] == before
    series.episode("S01E01").output.unlink()
    orch.run_once()
    assert series.episode("S01E01").output.exists()


def test_untagged_audio_is_assumed_original(orch, series):
    make_video(series.inbox / "S01E01.mkv", [("", "")])
    assert orch.run_once() == {"show/S01E01": "done"}
    assert streams(series)[1] == ("audio", "eng", 1)


def test_new_dub_beside_or_instead_of_the_old_one(root, orch, series, fake):
    series.config.write_text(OFF.replace("dub_tts=false", "dub_tts=true"))
    chain = tuple(
        passes.PassSpec("tts", "dub_tts", needs=("inventory",)) if s.name == "tts" else s
        for s in passes.CHAIN
    )
    fake("tts", dub)
    passes_chain, passes.CHAIN = passes.CHAIN, chain
    try:
        make_video(series.inbox / "S01E01.mkv", [("eng", ""), ("rus", "Old")])
        orch.run_once()
        assert [x["title"] for x in state(series)["mux"].result.metrics["layout"]] == [
            "", "", "Русский (AI dub)", "Old",
        ]  # fmt: skip
        with series.config.open("a") as f:
            f.write("[audio_policy]\noverwrite_existing_dub=true\n")
        orch.run_once()
        mux = state(series)["mux"].result
        assert [x["from"] for x in mux.metrics["layout"]] == ["e0", "e1", "tts"]
        assert [(u.track_id, u.disposition) for u in mux.track_updates] == [("e2", "replaced")]
        assert any(f.kind == "missing_dub" and "Svenska" in f.message for f in mux.flags)
    finally:
        passes.CHAIN = passes_chain


def test_repaired_track_replaces_its_media(orch, series, fake):
    def sync(ctx):
        track = next(t for t in ctx.manifest.tracks if t.role == "dub")
        out = make_audio(ctx.work / "fixed.wav")
        return PassResult(
            track_updates=[
                TrackUpdate(track_id=track.id, disposition="resynced", path=ctx.rel(out))
            ]
        )

    series.config.write_text(OFF.replace("resync_existing=false", "resync_existing=true"))
    fake("sync", sync)
    make_video(series.inbox / "S01E01.mkv", [("eng", ""), ("rus", "")])
    assert orch.run_once() == {"show/S01E01": "done"}
    out = media.probe(series.episode("S01E01").output)["streams"]
    assert [s["codec_name"] for s in out] == ["h264", "aac", "flac"]


def test_subtitles_without_lines_are_not_subtitles(orch, series):
    clip = make_video(series.inbox / "x.tmp.mkv", srt="Hi")
    header = series.inbox / "empty.tmpass"
    header.write_text("[Script Info]\nScriptType: v4.00+\n\n[Events]\nFormat: Start, End, Text\n")
    ffmpeg("-i", clip, "-f", "ass", "-i", header, "-map", 0, "-map", 1, "-c", "copy",
           "-metadata:s:s:1", "language=rus", series.inbox / "S01E01.mkv")  # fmt: skip
    clip.unlink()
    header.unlink()
    assert orch.run_once() == {"show/S01E01": "done"}
    assert [s[1] for s in streams(series) if s[0] == "subtitle"] == ["eng"]
    assert "Русский" in orch.db.exceptions()[0]["message"]


def beep_at(path, stream) -> float:
    """Second at which the beep starts in an audio stream, on the file's own clock."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", path, "-map", f"0:{stream}",
         "-af", "aresample=async=1:first_pts=0,silencedetect=n=-30dB:d=0.3", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return float(re.search(r"silence_end: ([\d.]+)", out.stderr)[1])


@pytest.mark.parametrize("shift", [0.6, -0.6])
def test_a_shift_survives_packaging_even_when_sound_starts_late(orch, series, fake, shift):
    beep = "sine=500:d=6,volume='between(t,2,3)':eval=frame"
    ffmpeg("-f", "lavfi", "-i", "testsrc=s=64x64:r=10:d=8", "-itsoffset", 1, "-f", "lavfi",
           "-i", beep, "-itsoffset", 1.5, "-f", "lavfi", "-i", beep, "-map", 0, "-map", 1, "-map",
           2, "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=rus", "-c:a", "aac",
           series.inbox / "S01E01.mkv")  # fmt: skip

    def sync(ctx):
        dub = next(t for t in ctx.manifest.tracks if t.role == "dub")
        path, stream, start = ctx.media(dub)
        assert path.suffix == ".mka" and stream == 1 and start == pytest.approx(1, abs=0.03)
        return PassResult(
            track_updates=[TrackUpdate(track_id=dub.id, disposition="resynced", shift_s=shift)]
        )

    series.config.write_text(OFF.replace("resync_existing=false", "resync_existing=true"))
    fake("sync", sync)
    assert orch.run_once() == {"show/S01E01": "done"}
    out = series.episode("S01E01").output
    assert beep_at(out, 1) == pytest.approx(3.0, abs=0.06)
    assert beep_at(out, 2) == pytest.approx(3.5 + shift, abs=0.06)


def test_unavailable_and_blocked_passes_do_not_stop_packaging(orch, series, monkeypatch):
    real = passes.load
    on = OFF.replace("translate_subs=false", "translate_subs=true")
    series.config.write_text(on.replace("dub_tts=false", "dub_tts=true"))
    monkeypatch.setattr(
        passes, "load",
        lambda n: {"translate": None, "tts": types.SimpleNamespace(VERSION=1)}.get(n, real(n)),
    )  # fmt: skip
    make_video(series.inbox / "S01E01.mkv")
    assert orch.run_once() == {"show/S01E01": "attention"}
    s = state(series)
    assert (s["translate"].status, s["tts"].status) == ("unavailable", "blocked")
    assert s["mux"].status == "done"
    for row in orch.db.exceptions():
        orch.db.resolve(row["id"])
    assert orch.db.jobs()[0]["status"] == "done"
    assert orch.run_once() == {"show/S01E01": "done"}


def test_retry_only_when_it_may_help(orch, series, fake):
    series.config.write_text(OFF.replace("resync_existing=false", "resync_existing=true"))
    make_video(series.inbox / "S01E01.mkv")

    def flaky(ctx):
        if fake.ran.count("sync") < 3:
            raise PassError("busy", retryable=True)
        return PassResult()

    fake("sync", flaky)
    assert orch.run_once() == {"show/S01E01": "done"}
    assert state(series)["sync"].attempts == 3

    def broken(ctx):
        raise RuntimeError("bug")

    fake("sync", broken, version=2)
    assert orch.run_once() == {"show/S01E01": "attention"}
    sync = state(series)["sync"]
    assert (sync.attempts, sync.error) == (1, "RuntimeError: bug")
    assert "Traceback" in (series.logs / "S01E01.log").read_text()


def test_a_new_sidecar_does_not_repeat_source_only_passes(orch, series, fake):
    series.config.write_text(OFF + "video_cleanup=true\n")
    fake("video_clean", lambda ctx: PassResult())
    make_video(series.inbox / "S01E01.mkv")
    orch.run_once()
    assert fake.ran == ["video_clean"]
    make_audio(series.inbox / "S01E01.sv.mka")
    orch.run_once()
    assert fake.ran == ["video_clean"]
    assert streams(series)[-1][:2] == ("audio", "swe")


def test_stop_returns_the_episode_to_pending_and_frees_the_gpu(orch, series, fake):
    series.config.write_text(OFF + "video_cleanup=true\n")
    make_video(series.inbox / "S01E01.mkv")

    def slow(ctx):
        assert orch.lease.holder()["owner"] == "show/S01E01 video_clean"
        threading.Timer(0.1, orch.stop).start()
        while True:
            ctx.check_cancel()

    fake("video_clean", slow)
    assert orch.run_once() == {"show/S01E01": "pending"}
    assert state(series)["video_clean"].status == "pending"
    assert orch.lease.holder() is None


def test_bad_config_and_bad_media_fail_without_stopping_others(orch, series):
    make_video(series.inbox / "S01E01.mkv")
    (series.inbox / "S01E01.toml").write_text("[mux]\nnope=1\n")
    (series.inbox / "S01E02.mkv").write_text("not a video")
    make_video(series.inbox / "S01E03.mkv")
    assert orch.run_once() == {
        "show/S01E01": "failed", "show/S01E02": "failed", "show/S01E03": "done",
    }  # fmt: skip
    assert "nope" in orch.db.exceptions()[0]["message"]


def test_one_orchestrator_per_root(root, orch, series):
    with orch.exclusive(), pytest.raises(AlreadyRunning):
        Orchestrator(root).run_once()


def test_cli(root, capsys):
    def cli(*args):
        code = main(["--root", str(root.dir), *args])
        return code, capsys.readouterr()

    assert cli("init")[0] == 0
    assert cli("new-series", "../evil")[0] == 2
    assert cli("new-series", "show")[0] == 0
    assert cli("new-series", "show")[0] == 2
    series = root.series("show")
    series.config.write_text(OFF)
    make_video(series.inbox / "S01E01.mkv", [("eng", ""), ("rus", "")])
    assert cli("run", "show", "S01E01")[0] == 0
    assert "e2" in cli("tracks", "show", "S01E01")[1].out
    assert cli("track", "show", "S01E01", "nope", "--drop-track")[0] == 2
    assert cli("track", "show", "S01E01", "e2", "--drop-track")[0] == 0
    assert cli("mux", "show", "S01E01")[0] == 0
    assert [s[1] for s in streams(series)] == [None, "eng"]
    assert cli("tts", "show", "S01E01")[0] == 1
    assert "S01E01: done" in cli("status")[1].out
    assert cli("status", "show", "S01E01")[0] == 0
    assert cli("exceptions", "--resolve", "99")[0] == 2
