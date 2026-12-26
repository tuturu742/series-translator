import json
import random
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from seriesdub import audio
from seriesdub.config import SeriesConfig


class SyncTests(unittest.TestCase):
    def test_alignment(self):
        pattern = random.Random(12).getrandbits(2000)
        self.assertEqual(audio._fit(pattern, pattern << 15, 50), (-0.75, 1, 1))
        self.assertEqual(audio._fit(pattern << 10, pattern, 50), (0.5, 1, 1))
        self.assertEqual(audio._fit(pattern, 0, 50), (0, 1, 0))

    def test_format(self):
        ass = "Dialogue: 0,0:00:07.00,0:00:08.00,Default,,0,0,0,,Hello"
        self.assertEqual(
            audio._shift(ass, -0.5, 1), ass.replace("07.00", "06.50").replace("08.00", "07.50")
        )
        srt = "1\n00:00:01,000 --> 00:00:03,000\n<i>Hi</i>\n"
        self.assertIn("00:00:01,001 --> 00:00:03,003\n<i>Hi</i>", audio._shift(srt, 0, 1.001))
        self.assertEqual(audio._anchors(srt).bit_count(), 40)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.source = self.root / "source.wav"
        audio._ff("-f", "lavfi", "-i", "sine=duration=4", self.source)
        self.track = dict(
            path=str(self.source),
            id="0",
            index=0,
            type="audio",
            disposition="kept-as-is",
            language="en",
        )
        audio._save(self.root / "manifest.json", {"tracks": [self.track]})
        self.cfg = {"source_lang": "en", "target_langs": ["sv"], "audio": {"demucs": False}}
        self.args = (self.root, self.source, self.root, self.cfg)

    def test_voice_lock(self):
        self.cfg["audio"].update(
            whisperx=[
                sys.executable,
                "-c",
                """
import json,sys,pathlib
out = pathlib.Path(sys.argv[sys.argv.index('--output_dir')+1])
(out/'speech.json').write_text(json.dumps({'segments':[dict(start=1,end=4,speaker='A',text='Hello')]}))
""",
            ],
            embedding_command=[sys.executable, "-c", "print([1,0])"],
            tts_command=[
                sys.executable,
                "-c",
                "import shutil,sys;shutil.copy(sys.argv[-2],sys.argv[-1])",
            ],
        )
        audio.asr(*self.args)
        for _ in range(2):
            self.assertEqual(audio.diarize(*self.args)["speakers"]["A"], "CHAR_001")
        script = json.loads((self.work / "transcript.json").read_text())
        self.assertEqual(script[0]["speaker"], "CHAR_001")
        audio._save(self.work / "sv.json", script)
        shutil.copy(self.source, self.work / "accompaniment.wav")
        self.assertEqual(audio.tts(*self.args)["generated"], ["sv"])
        with wave.open(str(self.work / "generated/sv.wav")) as wav:
            self.assertAlmostEqual(wav.getnframes() / wav.getframerate(), 4, delta=0.05)
        kept = list((self.work / "speech_lines/sv").glob("*.wav"))
        before = [p.stat().st_mtime_ns for p in kept]
        audio.tts(*self.args)  # nothing changed: the line is not spoken again
        self.assertEqual((len(kept), [p.stat().st_mtime_ns for p in kept]), (1, before))
        for broken in (kept[0].read_bytes()[:-100], b"RIFF"):
            kept[0].write_bytes(broken)
            self.assertEqual(audio.tts(*self.args)["generated"], ["sv"])
            self.assertGreater(kept[0].stat().st_size, len(broken))
        script[0]["end"] = 1.5
        script.append(dict(start=2, end=5, speaker="UNKNOWN", text="Hello"))
        script.append(dict(start=6, end=5, speaker="A", text="Invalid"))
        audio._save(self.work / "sv.json", script)
        (self.work / "accompaniment.wav").unlink()
        report = audio.tts(*self.args)
        self.assertEqual(report["generated"], ["sv"])
        issues = {w["kind"]: w["at_s"] for w in report["warnings"]}
        self.assertEqual(
            issues,
            {
                "tempo_capped": 1,
                "speech_overlap": 2,
                "fallback_voice": 2,
                "speech_failed": 6,
                "missing_accompaniment": 0,
            },
        )
        with wave.open(str(self.work / "generated/sv.wav")) as wav:
            self.assertAlmostEqual(wav.getnframes() / wav.getframerate(), 5, delta=0.05)
        audio._save(self.work / "sv.json", script[-1:])
        with self.assertRaisesRegex(ValueError, "No sv speech synthesized"):
            audio.tts(*self.args)
        self.cfg["target_langs"].append("ru")
        audio._save(self.work / "ru.json", script[:1])
        partial = audio.tts(*self.args)
        self.assertEqual(partial["generated"], ["ru"])
        self.assertIn("missing_dub", [item["kind"] for item in partial["warnings"]])

    def test_long_pauses_are_cut_and_short_ones_stay(self):
        from array import array

        def sound(seconds, level):
            return array("h", [level] * round(1000 * seconds))

        def spoken(pause):
            parts = sound(0.5, 0) + sound(1, 9000) + sound(pause, 0) + sound(1, 9000)
            return len(audio._short_pauses((parts + sound(2, 5)).tobytes(), 1000)) / 2000

        self.assertEqual([spoken(0.1), spoken(0.5), spoken(3)], [2.1, 2.16, 2.16])
        self.assertEqual(audio._short_pauses(sound(1, 0).tobytes(), 1000), b"")

    def test_songs_keep_the_original_singing(self):
        def line(start, end, sung):
            return dict(start=start, end=end, text="La", **({"sung": True} if sung else {}))

        lines = [line(0, 4.8, False), line(5, 6, True), line(8, 9, True), line(9.2, 10, False)]
        self.assertEqual(audio._songs(lines), [[4.8, 9.2]])
        self.assertEqual(audio._songs([line(20, 21, True), line(30, 31, True)])[1], [29.5, 31.5])
        self.assertEqual(audio._songs(lines[:1]), [])

    def test_respell_whole_words_only(self):
        lines = [dict(text="Smyth, Smythe and Smyths")]
        config = SeriesConfig.model_validate({"audio": {"spelling": {"Smyth": "Smith"}}})
        audio._respell(lines, config.audio.spelling)
        self.assertEqual(lines[0]["text"], "Smith, Smythe and Smyths")

    def test_mix_overlap(self):
        from array import array

        pending = array("h", [200, 32000, -32500])
        audio._mix(pending, array("h", [100, 1000, -1000, 3]).tobytes())
        self.assertEqual(list(pending), [300, 32767, -32768, 3])

    @unittest.skipUnless(shutil.which("espeak-ng"), "espeak-ng required")
    def test_missing_reference_bank(self):
        self.cfg["audio"]["tts_command"] = ["chatterbox"]
        audio._save(self.work / "sv.json", [dict(start=0, end=2, text="Hej")])
        report = audio.tts(*self.args)
        self.assertEqual(report["generated"], ["sv"])
        self.assertIn("espeak-ng", report["warnings"][0]["message"])

    def test_subtitles_for_another_cut_are_realigned_piece_by_piece(self):
        rng = random.Random(1)
        hz = audio.HZ
        speech, at = [], 2 * hz
        while at < 1500 * hz:
            length = rng.randint(hz // 2, 4 * hz)
            speech.append((at, at + length))
            at += length + rng.randint(hz // 4, 6 * hz)
        reference = 0
        for a, b in speech:
            if rng.random() < 0.9:  # the detector misses some speech
                reference |= ((1 << (b - a)) - 1) << a
        moves = [(0, 0.8), (500, -5.0), (1000, -11.2)]
        lag = [next(m for t, m in reversed(moves) if a >= t * hz) for a, _ in speech]
        cues = [
            (a + round(m * hz) + rng.randint(-3, 3), b + round(m * hz))
            for (a, b), m in zip(speech, lag, strict=True)
            if a + m * hz > 0
        ]
        pieces, confidence = audio._pieces(reference, cues)
        self.assertGreater(confidence, 0.5)
        for (start, offset), (moved_at, move) in zip(pieces, moves, strict=True):
            self.assertAlmostEqual(offset, -move, delta=0.1)
            self.assertAlmostEqual(start, moved_at + move, delta=12)

    def test_long_cue_uses_same_cap_as_its_span(self):
        hz = audio.HZ
        cues = [(0, 90 * hz)] + [(s * hz, (s + 1) * hz) for s in range(93, 170, 4)]
        reference = sum(((1 << (b - a)) - 1) << (a + hz) for a, b in cues)
        self.assertEqual(audio._fit_pieces(reference, cues, 4 * hz), [(0, hz, 1.0)])

    def test_cue_before_cut_keeps_previous_offset(self):
        moved = audio._shift_pieces("00:00:59,960 --> 00:01:00,000", [(0, 1), (60, -5)])
        self.assertEqual(moved, "00:01:00,960 --> 00:01:01,000")

    def test_pieces_move_each_cue_once(self):
        text = "1\n00:00:01,000 --> 00:00:02,000\nA\n\n2\n00:01:00,000 --> 00:01:01,500\nB\n"
        moved = audio._shift_pieces(text, [(1.0, 0.5), (60.0, -4.0)])
        self.assertIn("00:00:01,500 --> 00:00:02,500", moved)
        self.assertIn("00:00:56,000 --> 00:00:57,500", moved)

    def test_real_sync(self):
        raw = self.root / "signal.wav"
        audio._ff(
            "-f",
            "lavfi",
            "-i",
            "sine=duration=12,volume='if(between(t,1,2)+between(t,3,6)+between(t,8,9),1,0)':eval=frame",
            raw,
        )
        delayed = self.root / "delay.wav"
        audio._ff("-i", raw, "-af", "adelay=500", delayed)
        tracks = [
            dict(self.track, path=str(raw)),
            dict(self.track, path=str(delayed), id="1", language="sv"),
        ]
        audio._save(self.root / "manifest.json", {"tracks": tracks})
        self.assertEqual(audio.sync(*self.args)["sync"]["1"]["offset_ms"], -500)
        track = json.loads((self.root / "manifest.json").read_text())["tracks"][1]
        self.assertAlmostEqual(track["resync_s"], -0.5)  # moved when packaged, not re-encoded
        self.assertNotIn("replacement", track)
