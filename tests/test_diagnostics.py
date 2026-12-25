"""Unit tests for seriesdub.diagnostics."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

from seriesdub import diagnostics


def _make_test_video(path: Path, *, color: str = "blue", duration_s: float = 2.0) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=320x180:d={duration_s}:r=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def _make_pulsed_wav(path: Path, *, delay_ms: int = 0, duration_s: float = 4.0) -> Path:
    rate = 8000
    n_samples = int(rate * duration_s)
    # Place distinct 250ms tone bursts at asymmetric positions for a sharp peak
    bursts_ms = [500, 1200, 2300, 2900]
    buf = []
    for i in range(n_samples):
        t_ms = (i * 1000.0) / rate
        active = any(b + delay_ms <= t_ms <= b + delay_ms + 250 for b in bursts_ms)
        sample = int(18000 * math.sin(2.0 * math.pi * 440.0 * i / rate)) if active else 0
        buf.append(sample)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack(f"<{len(buf)}h", *buf))
    return path


class TestContactSheet(unittest.TestCase):
    def test_export_contact_sheet_raw_mask_json_and_cleaned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = _make_test_video(root / "raw.mkv", color="navy", duration_s=2.0)
            cleaned = _make_test_video(root / "cleaned.mkv", color="darkgreen", duration_s=2.0)
            mask_json = root / "logo_box.json"
            mask_json.write_text(
                json.dumps({"x": 20, "y": 15, "w": 60, "h": 30, "resolution": [320, 180]}),
                encoding="utf-8",
            )
            out_png = root / "sheet.png"
            report = diagnostics.export_contact_sheet(
                raw,
                out_png,
                mask_video=mask_json,
                cleaned_video=cleaned,
                num_frames=3,
                tile_width=160,
            )
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 100)
            self.assertEqual(report["columns"], ["raw", "mask", "cleaned"])
            self.assertEqual(len(report["timestamps"]), 3)
            self.assertEqual(report["width"], 160 * 3)
            self.assertEqual(report["frames_extracted"], 9)

    def test_export_episode_contact_sheet_autodiscovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "show"
            ep = series / "episodes" / "S01E01"
            (ep / "work").mkdir(parents=True)
            (series / "kb" / "video_masks").mkdir(parents=True)
            raw = _make_test_video(root / "S01E01.mkv", color="gray", duration_s=1.5)
            _make_test_video(ep / "work" / "video.mkv", color="black", duration_s=1.5)
            (series / "kb" / "video_masks" / "logo_box.json").write_text(
                json.dumps({"x": 10, "y": 10, "w": 40, "h": 20, "resolution": [320, 180]}),
                encoding="utf-8",
            )
            (ep / "manifest.json").write_text(
                json.dumps({"source": str(raw), "tracks": []}), encoding="utf-8"
            )
            out_png = root / "ep_sheet.png"
            report = diagnostics.export_episode_contact_sheet(
                series, ep, out_png, num_frames=2, tile_width=120
            )
            self.assertTrue(out_png.is_file())
            self.assertEqual(report["columns"], ["raw", "mask", "cleaned"])
            self.assertEqual(report["width"], 360)


class TestVadSyncCurve(unittest.TestCase):
    def test_export_vad_sync_curve_detects_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = root / "S01E01"
            ep.mkdir()
            (ep / "manifest.json").write_text(
                json.dumps(
                    {
                        "tracks": [
                            {
                                "id": "1",
                                "type": "audio",
                                "language": "ru",
                                "disposition": "resynced",
                                "sync": {"offset_ms": 350.0, "drift_ppm": 0.0, "confidence": 0.91},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            ref_wav = _make_pulsed_wav(root / "ref.wav", delay_ms=0)
            # Candidate occurs 350ms earlier -> needs +350ms shift to align with ref
            # Wait: delay_ms=+350 shifts candidate bursts later, so lag = -350ms
            cand_wav = _make_pulsed_wav(root / "cand.wav", delay_ms=350)

            out_dir = root / "diag"
            report = diagnostics.export_vad_sync_curve(
                ep,
                out_dir,
                reference_wav=ref_wav,
                target_wav=cand_wav,
                max_offset_s=1.5,
                frame_ms=50,
            )
            self.assertIsNotNone(report["peak_offset_ms"])
            self.assertAlmostEqual(abs(report["peak_offset_ms"]), 350.0, delta=60.0)
            self.assertGreater(report["peak_correlation"], 0.8)
            self.assertGreater(report["second_peak_margin"], 0.2)
            self.assertEqual(len(report["tracks"]), 1)
            self.assertTrue((out_dir / "vad_sync_curve.json").is_file())
            self.assertTrue((out_dir / "vad_sync_curve.csv").is_file())
            svg = (out_dir / "vad_sync_curve.svg").read_text(encoding="utf-8")
            self.assertIn("<svg", svg)
            self.assertIn("<polyline", svg)

    def test_export_vad_sync_curve_manifest_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = root / "S01E02"
            ep.mkdir()
            (ep / "manifest.json").write_text(
                json.dumps(
                    {
                        "episode_id": "S01E02",
                        "source": str(root / "S01E02.mkv"),
                        "fingerprint": "abc",
                        "tracks": [
                            {
                                "id": "e2",
                                "kind": "audio",
                                "role": "dub",
                                "path": str(root / "S01E02.mkv"),
                                "stream": 2,
                                "codec": "aac",
                                "language": "ru",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (ep / "state.json").write_text(
                json.dumps(
                    {
                        "passes": {
                            "sync": {
                                "status": "done",
                                "result": {
                                    "track_updates": [
                                        {
                                            "track_id": "e2",
                                            "disposition": "resynced",
                                            "path": "work/e2_sync.wav",
                                            "sync": {
                                                "offset_ms": -120.5,
                                                "drift_ppm": 12.0,
                                                "confidence": 0.94,
                                                "method": "linear",
                                            },
                                        }
                                    ]
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            out_dir = root / "diag"
            report = diagnostics.export_vad_sync_curve(ep, out_dir)
            self.assertIsNone(report["peak_offset_ms"])
            self.assertEqual(len(report["tracks"]), 1)
            self.assertEqual(report["tracks"][0]["id"], "e2")
            self.assertEqual(report["tracks"][0]["offset_ms"], -120.5)
            self.assertEqual(report["tracks"][0]["method"], "linear")
            self.assertTrue((out_dir / "vad_sync_curve.svg").is_file())


class TestSpeakerSimilarity(unittest.TestCase):
    def test_npy_roundtrip_and_kb_similarity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "show"
            voices = series / "kb" / "voices"
            diagnostics.write_npy_vector(voices / "CHAR_001" / "embedding.npy", [1.0, 0.0, 0.0])
            diagnostics.write_npy_vector(voices / "CHAR_002" / "embedding.npy", [0.0, 1.0, 0.0])
            diagnostics.write_npy_vector(voices / "CHAR_003" / "embedding.npy", [0.95, 0.31, 0.0])
            (voices / "manifest.json").write_text(
                json.dumps(
                    {
                        "characters": {
                            "CHAR_001": {"name": "Vance"},
                            "CHAR_002": {"name": "Elena"},
                            "CHAR_003": {"name": "Clone"},
                        },
                        "speaker_match_threshold": 0.72,
                    }
                ),
                encoding="utf-8",
            )

            vec = diagnostics.read_npy_vector(voices / "CHAR_001" / "embedding.npy")
            self.assertEqual(vec, [1.0, 0.0, 0.0])

            out_dir = root / "out_kb"
            report = diagnostics.export_speaker_similarity(series, out_dir)
            self.assertEqual(report["mode"], "kb_self_similarity")
            self.assertEqual(report["rows"], ["CHAR_001", "CHAR_002", "CHAR_003"])
            self.assertAlmostEqual(report["matrix"][0][0], 1.0, places=5)
            self.assertAlmostEqual(report["matrix"][0][1], 0.0, places=5)
            self.assertGreater(report["matrix"][0][2], 0.9)
            self.assertEqual(report["best_matches"]["CHAR_001"]["match"], "CHAR_003")
            self.assertTrue((out_dir / "speaker_similarity.json").is_file())
            self.assertTrue((out_dir / "speaker_similarity.csv").is_file())
            svg = (out_dir / "speaker_similarity.svg").read_text(encoding="utf-8")
            self.assertIn("<svg", svg)
            self.assertIn("CHAR_001", svg)

    def test_episode_similarity_json_and_ambiguity_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "show"
            ep = series / "episodes" / "S01E01"
            (ep / "work").mkdir(parents=True)
            (series / "kb" / "voices").mkdir(parents=True)
            (series / "kb" / "voices" / "manifest.json").write_text(
                json.dumps(
                    {
                        "characters": {
                            "CHAR_001": {"name": "Vance"},
                            "CHAR_002": {"name": "Elena"},
                        },
                        "speaker_match_threshold": 0.72,
                    }
                ),
                encoding="utf-8",
            )
            (ep / "work" / "similarity.json").write_text(
                json.dumps(
                    {
                        "SPEAKER_00": {"CHAR_001": 0.89, "CHAR_002": 0.21},
                        "SPEAKER_01": {"CHAR_001": 0.78, "CHAR_002": 0.76},
                    }
                ),
                encoding="utf-8",
            )
            out_dir = root / "out_ep"
            report = diagnostics.export_speaker_similarity(series, out_dir, episode=ep)
            self.assertEqual(report["mode"], "episode_to_kb")
            self.assertEqual(report["best_matches"]["SPEAKER_00"]["match"], "CHAR_001")
            self.assertTrue(report["best_matches"]["SPEAKER_00"]["above_threshold"])
            self.assertEqual(len(report["ambiguous_pairs"]), 1)
            self.assertEqual(report["ambiguous_pairs"][0]["speaker"], "SPEAKER_01")


if __name__ == "__main__":
    unittest.main()
