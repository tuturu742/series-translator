import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from seriesdub import media_worker as media


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
class MediaTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.episode = self.root / "episodes/S01E01"
        self.generated = self.episode / "work/generated"
        self.generated.mkdir(parents=True)
        self.source = self.root / "my show.mkv"
        self.output = self.episode / "out/S01E01.mkv"
        self.config = {"source_lang": "en", "target_langs": ["ru", "sv"], "plan": ["mux"]}
        self.args = (self.root, self.source, self.episode, self.config)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=160x90:d=1",
                "-f",
                "lavfi",
                "-i",
                "sine=d=1",
                "-c:v",
                "ffv1",
                "-c:a",
                "flac",
                "-colorspace",
                "bt709",
                self.source,
            ],
            check=True,
        )
        self.sub = self.root / "my show.sv.srt"
        self.sub.write_text("1\n00:00:00,000 --> 00:00:00,700\nHej!\n")

    def test_sidecar_and_atomic_mux(self):
        (self.root / "my show2.srt").touch()
        self.config["use_base"] = [2]
        self.assertEqual(media.inventory(*self.args)["tracks"], 3)
        manifest = json.loads((self.episode / "manifest.json").read_text())
        self.assertEqual(manifest["tracks"][2]["disposition"], "used-as-base")
        self.assertEqual(media.mux(*self.args)["tracks"], 3)
        streams = media.probe(self.output)["streams"]
        self.assertEqual([s["codec_name"] for s in streams], ["ffv1", "flac", "subrip"])
        self.assertEqual([s["tags"]["language"] for s in streams[1:]], ["eng", "swe"])
        previous = self.output.read_bytes()
        self.sub.unlink()
        with self.assertRaises(RuntimeError):
            media.mux(*self.args)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_generated_and_legacy(self):
        for path in [self.root / "my show.ru.wav", self.generated / "ru.wav"]:
            subprocess.run(["ffmpeg", "-v", "error", "-i", self.source, path], check=True)
        shutil.copy(self.sub, self.generated / "ru.srt")
        self.config.update(plan=["translate", "tts", "mux"], drop_track=[3])
        media.inventory(*self.args)
        self.assertEqual(media.mux(*self.args)["tracks"], 5)
        self.config["audio_policy"] = {"overwrite_existing_dub": True}
        self.config["mux"] = dict(default_audio_lang="ru", dub_codec="aac", dub_bitrate="64k")
        self.assertEqual(media.mux(*self.args)["tracks"], 4)
        dubs = [s for s in media.probe(self.output)["streams"] if s["codec_type"] == "audio"]
        self.assertEqual([s["disposition"]["default"] for s in dubs], [0, 1])
        self.assertEqual(dubs[-1]["codec_name"], "aac")
        self.config["plan"] = ["mux"]
        self.assertEqual(media.mux(*self.args)["tracks"], 3)

    def test_video_clean(self):
        self.config["_manifest"] = "work/worker-manifest.json"
        masks = self.root / "kb/video_masks"
        masks.mkdir(parents=True)
        (masks / "logo_box.json").write_text('{"x":5,"y":5,"w":100,"h":50,"resolution":[160,90]}')
        self.config.update(
            plan=["video_clean", "mux"],
            video_clean=dict(
                remove_logo=True, keep_original_video_track=True, target_height=72, deblock=True
            ),
        )
        media.inventory(*self.args)
        self.assertEqual(media.video_clean(*self.args)["warnings"], ["flagged:mask_drift"])
        media.mux(*self.args)
        streams = media.probe(self.output)["streams"]
        self.assertEqual([s["height"] for s in streams[:2]], [72, 90])
        self.assertEqual(streams[0]["color_space"], "bt709")

    def test_mp4_subtitle_and_resynced_replacement(self):
        mp4 = self.source.with_suffix(".mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                self.source,
                "-i",
                self.sub,
                "-map",
                "0",
                "-map",
                "1",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                "-c:s",
                "mov_text",
                "-metadata:s:s:0",
                "language=swe",
                mp4,
            ],
            check=True,
        )
        args = (self.root, mp4, self.episode, self.config)
        media.inventory(*args)
        path = self.episode / "manifest.json"
        manifest = json.loads(path.read_text())
        replacement = self.episode / "work/replacement.srt"
        replacement.write_text(self.sub.read_text().replace("Hej!", "Hello!"))
        manifest["tracks"][3].update(replacement=str(replacement), disposition="resynced")
        path.write_text(json.dumps(manifest))
        self.sub.unlink()
        self.assertEqual(media.mux(*args)["tracks"], 4)
        subs = media.probe(self.output)["streams"][2:]
        self.assertEqual([s["codec_name"] for s in subs], ["subrip", "subrip"])
        text = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", self.output, "-map", "0:3", "-f", "srt", "-"], text=True
        )
        self.assertIn("Hello!", text)
