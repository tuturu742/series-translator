import json
import random
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from seriesdub import audio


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
