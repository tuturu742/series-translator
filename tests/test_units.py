import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from seriesdub import inbox, languages, passes, speech, templates
from seriesdub.config import ConfigError, load_global, load_runtimes, load_series
from seriesdub.db import JobDB
from seriesdub.lease import GpuLease, LeaseTimeout
from seriesdub.models import Flag
from seriesdub.passes.inventory import decode_subtitle
from seriesdub.paths import check_name


def series_config(tmp_path, text, override=None, defaults=None):
    path = tmp_path / "series.toml"
    path.write_text(text)
    over = None
    if override is not None:
        over = tmp_path / "S01E01.toml"
        over.write_text(override)
    return load_series(path, defaults or {}, over)


def test_templates_match_the_defaults(tmp_path):
    assert series_config(tmp_path, templates.SERIES) == series_config(tmp_path, "")
    for text, load in ((templates.GLOBAL, load_global), (templates.RUNTIMES, load_runtimes)):
        path = tmp_path / "x.toml"
        path.write_text(text)
        assert load(path) == load(tmp_path / "missing.toml")


def test_config_layers(tmp_path):
    c = series_config(
        tmp_path,
        '[mux]\ndub_codec="flac"\n',
        override='[mux]\ndub_bitrate="96k"\n',
        defaults={"mux": {"dub_codec": "aac", "default_audio_lang": "ru"}},
    )
    assert (c.mux.dub_codec, c.mux.dub_bitrate, c.mux.default_audio_lang) == ("flac", "96k", "ru")


@pytest.mark.parametrize(
    "text",
    [
        "[passes]\nvideo_clean=true\n",
        '[series]\nsource_lang="ru"\n',
        "[passes]\nwiki_enrichment=true\n[wiki]\nenabled=false\n",
        "not toml",
    ],
)
def test_config_errors(tmp_path, text):
    with pytest.raises(ConfigError, match=r"series\.toml"):
        series_config(tmp_path, text)


@pytest.mark.parametrize("text", ['[audio]\ntts_command=["sh"]\n', '[llm]\nmodel="x"\n'])
def test_inbox_overrides_cannot_set_commands_or_servers(tmp_path, text):
    assert series_config(tmp_path, text)
    with pytest.raises(ConfigError):
        series_config(tmp_path, "", override=text)


def test_either_switch_enables_video_cleanup(tmp_path):
    for text in ("[video_clean]\nenabled=true\n", "[passes]\nvideo_cleanup=true\n"):
        c = series_config(tmp_path, text)
        assert c.passes.video_cleanup and c.video_clean.enabled


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("Show.S01E02.1080p.x264", "S01E02"),
        ("show s1e2", "S01E02"),
        ("Show.S01E02-E03", "S01E02E03"),
        ("Show 2x05 1920x1080", "S02E05"),
        ("[Grp] Show - 07 [1080p]", "S01E07"),
        ("[Grp] Show - 07v2", "S01E07"),
        ("Movie 1920x1080", None),
        ("Blade Runner - 2049", None),
    ],
)
def test_episode_id(stem, expected):
    assert inbox.episode_id(stem) == expected


def test_fallback_ids_are_safe_and_distinct():
    a, b = inbox.fallback_id("Фильм первый"), inbox.fallback_id("Фильм второй")
    assert a != b
    assert check_name(a) and check_name(inbox.fallback_id("../../x y"))


@pytest.mark.parametrize("name", ["..", "a/b", "", ".hidden", "-x"])
def test_unsafe_names(name):
    with pytest.raises(ValueError):
        check_name(name)


def test_name_hints():
    def h(path, stem="The Russian Doll S01E01"):
        return inbox.hints(Path(path), stem)

    assert h("The Russian Doll S01E01.srt").language is None
    assert h("The Russian Doll S01E01.sv.srt").language == "sv"
    assert h("Subs/rus/S01E01.srt").language == "ru"
    assert h("Subs/rus/S01E01.eng.srt").language == "en"
    x = h("The Russian Doll S01E01.en.forced.sdh.srt")
    assert x.forced and x.hearing_impaired


def test_scan_matches_sidecars(tmp_path):
    names = ["Show.S01E01.mkv", "Show.S01E01.ru.srt", "Subs/en/1x01.srt", "S01E01.toml",
             "S01E01.alt.mp4", "Film.mkv", "Film.ru.srt", "S09E09.srt", ".hidden.mkv"]  # fmt: skip
    for n in names:
        (tmp_path / n).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / n).touch()
    s = inbox.scan(tmp_path)
    ep = s.episodes["S01E01"]
    assert [f.name for f in ep.sidecars] == ["Show.S01E01.ru.srt", "1x01.srt"]
    assert ep.override.name == "S01E01.toml"
    assert len(ep.duplicates) == 1
    assert [f.name for f in s.orphans] == ["S09E09.srt"]
    assert len(s.episodes) == 2
    assert inbox.scan(tmp_path, settle_s=60).episodes == {}


def test_subtitle_encodings():
    text = "1\n00:00:01,000 --> 00:00:02,000\nПривет, командир Вэнс\n"
    for enc in ("utf-8", "utf-8-sig", "utf-16", "cp1251"):
        assert decode_subtitle(text.encode(enc), None)[0] == text
    sv = "Hej på dig, överste"
    assert decode_subtitle(sv.encode("cp1252"), None)[0] == sv


def test_languages():
    assert languages.normalize("und") is None
    assert languages.normalize("en-US") == "en"
    assert languages.normalize("jpn") == "jpn"
    assert languages.matroska("sv") == "swe"


def test_lease_excludes_and_reports(tmp_path):
    lease = GpuLease(tmp_path / "gpu.lock")
    assert lease.holder() is None
    with lease.hold("a", 1):
        assert lease.holder()["owner"] == "a"
        with pytest.raises(LeaseTimeout, match="'a'"):
            with lease.hold("b", 0.1, poll_s=0.02):
                pass
    assert lease.holder() is None


def test_lease_outlives_orchestrator_while_worker_runs(tmp_path):
    path = tmp_path / "gpu.lock"
    code = (
        "import os,sys,subprocess\n"
        "from pathlib import Path\n"
        "from seriesdub.lease import GpuLease\n"
        "with GpuLease(Path(sys.argv[1])).hold('x', 1) as fd:\n"
        "    p = subprocess.Popen(['sleep', '30'], stdout=-3, stderr=-3, pass_fds=(fd,))\n"
        "    print(p.pid, flush=True)\n"
        "    os._exit(1)\n"
    )
    out = subprocess.run([sys.executable, "-c", code, path], capture_output=True, text=True)
    pid = int(out.stdout)
    lease = GpuLease(path)
    assert lease.holder()["owner"] == "x"
    os.kill(pid, 9)
    deadline = time.time() + 5
    while lease.holder() and time.time() < deadline:
        time.sleep(0.05)
    assert lease.holder() is None


def test_chain_order_is_consistent():
    seen = set()
    for spec in passes.CHAIN:
        assert set(spec.needs) | set(spec.uses) <= seen
        seen.add(spec.name)


def test_repeated_flags_update_but_stay_resolved(tmp_path):
    db = JobDB(tmp_path / "jobs.sqlite")
    db.replace_flags("s", "e", "p", [Flag(kind="k", message="m"), Flag(kind="old", message="m")])
    assert db.resolve(db.exceptions()[0]["id"])
    db.replace_flags("s", "e", "p", [Flag(kind="k", message="m", severity="error")])
    assert db.exceptions() == []
    (row,) = db.exceptions(include_resolved=True)
    assert (row["kind"], row["severity"]) == ("k", "error")
    db.close()


def test_transcript_lines_keep_speakers_apart_and_fit_subtitles():
    def say(text, start, each=0.3):
        return [
            {"text": " " + w, "start": start + i * each, "end": start + (i + 1) * each}
            for i, w in enumerate(text.split())
        ]

    long = "one two three four five six seven, eight nine ten " * 3
    words = say("Hello there.", 0) + say("Hi. Yes.", 0.7) + say(long, 10)
    out = speech.lines(words, lambda a, b: "A" if a < 0.6 else "B")
    assert [(x["speaker"], x["text"]) for x in out[:2]] == [
        ("A", "Hello there."),
        ("B", "Hi. Yes."),
    ]
    assert all(x["end"] - x["start"] <= speech.MAX_LINE_S for x in out)
    assert all(len(x["text"]) <= speech.MAX_LINE_CHARS for x in out)
    assert " ".join(x["text"] for x in out[2:]).split() == long.split()


def test_a_first_word_timed_too_early_joins_its_sentence():
    def word(text, start, end):
        return {"text": " " + text, "start": start, "end": end}

    words = [word("Hello.", 0, 1), word("We", 1, 1.4), word("should", 3, 3.3), word("go.", 3.3, 4)]
    out = speech.lines(speech.rejoin(words), lambda a, b: "A")
    assert [(x["start"], x["text"]) for x in out] == [(0, "Hello."), (2.7, "We should go.")]
    words[1]["text"] = " Well,"  # a pause after a comma is meant
    assert speech.rejoin(words) == words


def test_cries_are_lines_of_their_own():
    assert speech.is_cry("Wiii! Ha ha, åh...")
    assert not speech.is_cry("Oh no!") and not speech.is_cry("...")
    said = [("Yes.", 0, 1), ("Waaa!", 1, 2), ("Come!", 2, 3)]
    words = [{"text": " " + t, "start": a, "end": b} for t, a, b in said]
    out = speech.lines(words, lambda a, b: "A")
    assert [x.get("undubbed", False) for x in out] == [False, True, False]


def test_shouts_the_detector_misses_are_added():
    np = pytest.importorskip("numpy")
    audio = np.zeros(speech.RATE * 6, dtype="float32")
    for start in (1, 4):
        audio[start * speech.RATE : (start + 1) * speech.RATE] = 0.3
    assert speech.loud_voices(audio, [(1.0, 2.0)]) == [(1.0, 2.0), (4.0, 5.0)]
    assert speech.loud_voices(audio, []) == []


def test_whisper_windows_cut_in_silence():
    windows = speech._windows([(0, 5), (6, 20), (21, 30), (60, 130)])
    assert windows[:2] == [(0, 20), (21, 30)]
    assert windows[2:] == [(60, 88), (88, 116), (116, 130)]


def test_word_times_leave_out_pauses():
    words = [
        {"text": " no.", "start": 1.0, "end": 4.0},
        {"text": " Why?", "start": 4.0, "end": 5.0},
    ]
    a, b = speech.fit_to_speech(words, [(1.2, 1.6), (4.3, 4.9)])
    assert (a["start"], a["end"]) == pytest.approx((1.15, 1.65))
    assert (b["start"], b["end"]) == pytest.approx((4.25, 4.95))


def test_alike_voices_are_merged_and_others_kept():
    np = pytest.importorskip("numpy")
    from seriesdub.speech import _merge_voices

    x = np.array([[1, 0, 0], [0.9, 0.4, 0], [0, 0, 1]], dtype=float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    labels = _merge_voices(x, np.array([0, 1, 2]))
    assert labels[0] == labels[1] != labels[2]


def _heard(text, step=0.5):
    return [
        {"text": " " + w, "start": i * step, "end": (i + 1) * step}
        for i, w in enumerate(text.split())
    ]


def test_subtitles_correct_misheard_words_and_punctuation():
    from seriesdub.speech import correct

    words = _heard("The baker locked at the clock Marina was late I know Bought two loaves")
    cues = [
        {"start": 0, "end": 3, "text": "(clicks)\nTHE BAKER LOOKED\nAT THE CLOCK."},
        {"start": 3, "end": 7, "text": "- MARTINA WAS LATE.\n- I KNOW. BOUGHT TWO LOAVES."},
    ]
    fixed, replaced = correct(words, cues)
    text = "".join(w["text"] for w in fixed).strip()
    assert text == "The baker looked at the clock. Martina was late. I know. Bought two loaves."
    assert replaced == 2
    assert [w["start"] for w in fixed] == [w["start"] for w in words]


def test_shortened_subtitles_do_not_change_the_transcript():
    from seriesdub.speech import correct

    words = _heard("Well I really do not think that we should be going there tonight")
    assert correct(words, [{"start": 0, "end": 6, "text": "We should stay home."}]) == (words, 0)


def test_distant_caption_does_not_change_punctuation():
    from seriesdub.speech import correct

    words = _heard("I know the answer")
    cues = [{"start": 60, "end": 63, "text": "I KNOW. THE ANSWER?"}]
    assert correct(words, cues) == (_heard("I know the answer"), 0)


def test_recapitalizing_unmatched_speech_leaves_input_intact():
    from seriesdub.speech import correct

    words = _heard("Yes well I agree")
    correct(words, [{"start": 0, "end": 3, "text": "YES. I AGREE."}])
    assert words == _heard("Yes well I agree")


def test_a_voice_reference_holds_one_person():
    from seriesdub.speech import one_voice

    a, b = [1.0, 0.0], [0.0, 1.0]
    # The longest line belongs to someone else in the same group.
    assert one_voice([b, a, a, a], [6.0, 3.0, 3.0, 3.0]) == [1, 2, 3]
    assert one_voice([a, a, a], [5.0, 5.0, 5.0]) == [0, 1]
    assert one_voice([a], [2.0]) == [0]
    assert one_voice([], []) == []


def test_voice_model_is_chosen_per_language():
    import pytest
    from pydantic import ValidationError

    from seriesdub.config import AudioConfig

    assert AudioConfig(tts_models={"ru": "voxcpm2"}).tts_models == {"ru": "voxcpm2"}
    with pytest.raises(ValidationError):
        AudioConfig(tts_models={"ru": "unknown"})
