"""Offline pass integration using a fixed response at the model boundary."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from seriesdub import knowledge, media, runtime, watch


@unittest.skipUnless(
    all(shutil.which(exe) for exe in ("ffmpeg", "ffprobe", "espeak-ng")),
    "requires FFmpeg and eSpeak NG",
)
class DubbingTest(unittest.TestCase):
    @patch.object(knowledge, "_chat")
    def test_subtitle_to_two_dubs(self, chat):
        with tempfile.TemporaryDirectory() as tmp:
            series = Path(tmp) / "series/sample"
            source = series / "inbox/S01E01.mkv"
            source.parent.mkdir(parents=True)
            episode = series / "episodes/S01E01"
            (episode / "work").mkdir(parents=True)
            (episode / "out").mkdir()
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=size=64x64:duration=3",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=d=3",
                    "-c:v",
                    "ffv1",
                    "-c:a",
                    "flac",
                    source,
                ],
                check=True,
            )
            source.with_suffix(".en.srt").write_text("1\n00:00:00,100 --> 00:00:02,800\nHello\n\n")
            (series / "series.toml").write_text(
                '[series]\ntarget_langs=["sv","ru"]\n[passes]\nresync_existing=false\n'
                "asr_and_diarize=false\n[audio]\npreview_espeak=true\n"
            )
            chat.side_effect = [
                reply
                for line in ("Hej", "Привет")
                for reply in ({"draft": [line]}, {"subtitles": [line], "speech": [line]})
            ]

            dispatch = runtime.run_stage_in_worker

            def dispatch_with_model_fixture(stage, *args, **kwargs):
                if stage == "translate":
                    return knowledge.translate(*args)
                return dispatch(stage, *args, mode="local", **kwargs)

            with patch.object(
                runtime, "run_stage_in_worker", side_effect=dispatch_with_model_fixture
            ):
                watch.submit_episode(Path(tmp), source)
                watch.submit_episode(Path(tmp), source)
            self.assertEqual(chat.call_count, 4)
            (output,) = (episode / "out").glob("*.mkv")
            tracks = media.probe(output)["streams"]
            for kind in ("audio", "subtitle"):
                self.assertCountEqual(
                    [s["tags"]["language"] for s in tracks if s["codec_type"] == kind],
                    ["eng", "swe", "rus"],
                )
