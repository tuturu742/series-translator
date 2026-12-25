import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from seriesdub import media, tui, watch


class WatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.series = self.root / "series/sample"
        self.source = self.series / "inbox/S01E01.mkv"
        self.source.parent.mkdir(parents=True)
        self.source.touch()
        (self.series / "series.toml").write_text(
            "[passes]\nresync_existing=false\nasr_and_diarize=false\nwiki_enrichment=false\n"
            "translate_subs=false\ndub_tts=false\n"
        )

    def test_settle(self):
        calls = []
        watcher = watch.Inbox(self.root, calls.append)
        with patch("seriesdub.watch.time.monotonic", side_effect=[0, 4, 6, 9, 10]):
            watcher.poll()
            self.source.write_bytes(b"partial")
            watcher.poll()
            watcher.poll()
            self.assertEqual(calls, [])
            watcher.poll()
            watcher.poll()
            self.assertEqual(calls, [self.source])

    def test_failure_isolation(self):
        other = self.source.with_name("S01E02.mp4")
        other.touch()
        calls = []

        def run(path):
            calls.append(path)
            if path == self.source:
                raise ValueError("bad input")

        watcher = watch.Inbox(self.root, run, settle=0)
        watcher.paused.set()
        watcher.poll()
        self.assertFalse(calls)
        watcher.paused.clear()
        watcher.poll()
        watcher.poll()
        self.assertEqual(calls, [self.source, other])
        self.assertEqual(watcher.errors, {self.source: "bad input"})

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_late_subtitles(self):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=size=64x64:duration=1",
                "-c:v",
                "ffv1",
                self.source,
            ],
            check=True,
        )
        episode = self.series / "episodes/S01E01"
        (episode / "work").mkdir(parents=True)
        (episode / "out").mkdir()

        def run(path):
            watch.submit_episode(self.root, path)

        watcher = watch.Inbox(self.root, run, settle=0)
        watcher.poll()
        self.assertFalse(watcher.errors, watcher.errors)
        self.source.with_suffix(".sv.srt").write_text("1\n00:00:00,000 --> 00:00:00,800\nHej!\n")
        watcher.poll()
        self.assertFalse(watcher.errors, watcher.errors)
        streams = media.probe(episode / "out/S01E01.mkv")["streams"]
        self.assertEqual([s["codec_type"] for s in streams], ["video", "subtitle"])
        self.assertIn("sv", " ".join(tui.assets(episode)))

    def test_telemetry(self):
        device = self.root / "card1/device"
        device.mkdir(parents=True)
        (device / "mem_info_vram_used").write_text(str(2**30))
        self.assertIn("VRAM 1.0GiB", tui.telemetry(self.root, self.root / "missing"))

    def test_dashboard(self):
        watcher = watch.Inbox(self.root, self.fail)
        episode = self.series / "episodes/S01E01"
        episode.mkdir(parents=True)
        (episode / "state.json").write_text(
            '{"passes":{"inventory":{"status":"done"},'
            '"sync":{"status":"failed","error":"missing audio"}}}'
        )
        row = tui.snapshot(self.source, watcher)
        self.assertIn("failed", row["status"])
        self.assertIn("missing audio", row["alerts"][0])
        self.assertEqual(row["bar"], "[#####-----]")
        with (
            patch("seriesdub.tui.curses.curs_set"),
            patch("seriesdub.tui.curses.wrapper") as screen,
        ):
            screen.getmaxyx.return_value = (24, 80)
            screen.getch.side_effect = [9, 9, 9, ord("p"), ord("q")]
            tui.console(screen, watcher)
            self.assertTrue(watcher.paused.is_set())

    def test_resolved_timestamp(self):
        from seriesdub.db import JobDB
        from seriesdub.models import Flag

        watcher = watch.Inbox(self.root, self.fail)
        episode = self.series / "episodes/S01E01"
        episode.mkdir(parents=True)
        flag = Flag(kind="overlap", message="Mixed speech", at_s=12.5)
        (episode / "state.json").write_text(
            '{"passes":{"tts":{"status":"done","result":{"flags":['
            + flag.model_dump_json()
            + "]}}}}"
        )
        self.assertEqual(tui.snapshot(self.source, watcher)["times"], [12.5])
        db = JobDB(self.root / "run/jobs.sqlite")
        self.addCleanup(db.close)
        db.replace_flags("sample", "S01E01", "tts", [flag])
        db.resolve(db.exceptions()[0]["id"])
        row = tui.snapshot(self.source, watcher, tui.resolved_flags(self.root))
        self.assertEqual(row["times"], [])
        self.assertEqual(row["alerts"], [])
