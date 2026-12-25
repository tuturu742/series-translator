import subprocess
from pathlib import Path

import pytest

from seriesdub.orchestrator import Orchestrator, init_series
from seriesdub.paths import Root

SRT = "1\n00:00:00,500 --> 00:00:01,500\n{}\n"
OFF = "[passes]\nresync_existing=false\nasr_and_diarize=false\nwiki_enrichment=false\n" \
      "translate_subs=false\ndub_tts=false\n"  # fmt: skip


def ffmpeg(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def make_audio(path: Path, seconds: float = 3) -> Path:
    ffmpeg("-f", "lavfi", "-i", f"sine=300:d={seconds}", path)
    return path


def make_video(path: Path, audio=(("eng", ""),), srt: str | None = None, seconds=3) -> Path:
    """A small clip. `audio` is (language, title) per track; language "" leaves it untagged."""
    path.parent.mkdir(parents=True, exist_ok=True)
    args = ["-f", "lavfi", "-i", f"testsrc=s=160x90:r=10:d={seconds}"]
    for n, _ in enumerate(audio):
        args += ["-f", "lavfi", "-i", f"sine={400 + 200 * n}:d={seconds}"]
    if srt is not None:
        sub = path.with_suffix(".tmpsrt")
        sub.write_text(SRT.format(srt))
        args += ["-f", "srt", "-i", sub]
    for n in range(1 + len(audio) + (srt is not None)):
        args += ["-map", n]
    for n, (lang, title) in enumerate(audio):
        if lang:
            args += [f"-metadata:s:a:{n}", f"language={lang}"]
        args += [f"-metadata:s:a:{n}", f"title={title}"]
    if srt is not None:
        args += ["-c:s", "mov_text" if path.suffix == ".mp4" else "srt",
                 "-metadata:s:s:0", "language=eng"]  # fmt: skip
    ffmpeg(*args, "-c:v", "libx264", "-c:a", "aac", path)
    if srt is not None:
        sub.unlink()
    return path


@pytest.fixture
def root(tmp_path) -> Root:
    r = Root(tmp_path / "srv")
    r.global_config.parent.mkdir(parents=True)
    r.global_config.write_text("[orchestrator]\ninbox_settle_s = 0\nretry_delay_s = 0\n")
    return r


@pytest.fixture
def series(root):
    init_series(root, "show", OFF)
    return root.series("show")


@pytest.fixture
def orch(root, series):
    o = Orchestrator(root)
    yield o
    o.db.close()
