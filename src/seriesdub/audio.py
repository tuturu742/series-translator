"""Audio passes. External model processes run without shell expansion."""

import functools
import hashlib
import itertools
import json
import math
import re
import statistics
import subprocess
import tempfile
import wave
from array import array
from pathlib import Path

from . import knowledge, speech
from .media import input_args

# This value of a command setting selects the models in speech.py.
BUILTIN = ["builtin"]


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def _ff(*args):
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *map(str, args)]
    done = subprocess.run(command, stderr=subprocess.PIPE, text=True, errors="replace")
    if done.returncode:
        raise ValueError(f"ffmpeg failed: {done.stderr.strip()[-500:]}")


def _input(track):
    if track.get("replacement"):
        return ["-i", track["replacement"], "-map", "0:0"]
    source = input_args(track["path"], track.get("shift_s", 0))
    return [*source, "-map", f"0:{track['index']}"]


def _original(tracks, lang):
    audio = [t for t in tracks if t["type"] == "audio" and t["disposition"] != "dropped"]
    if not audio:
        raise ValueError("No audio reference track")
    return min(audio, key=lambda t: (not t.get("embedded", True), t["language"] != lang))


# Speech activity proxy, one bit per 50 ms. Integer operations correlate
# full episodes without adding a numerical runtime to the orchestrator.
HZ = 20
TOLERANCE_S = 0.08  # nobody notices less, and the measurement has steps of 0.05


def _activity(track):
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            *_input(track),
            "-af",
            "highpass=f=250,aresample=async=1:first_pts=0",
            "-ar",
            "2000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "-",
        ]
    )
    samples = array("h", data)
    energies = [max(samples[i : i + 100]) for i in range(0, len(samples), 100)]
    threshold = max(120, statistics.median(energies) * 0.55)
    return int("".join("1" if e > threshold else "0" for e in reversed(energies)), 2)


def _speech_bits(track, work):
    """Like _activity, from a voice detector: subtitles follow speech, not loudness."""
    wav = work / "sync-reference.wav"
    try:
        _ff(*_input(track), "-af", "aresample=async=1:first_pts=0", "-ar", 16000, "-ac", 1, wav)
        spans = speech.voice_activity(wav)
    finally:
        wav.unlink(missing_ok=True)
    bits = 0
    for start, end in spans:
        a, b = round(start * HZ), round(end * HZ)
        bits |= ((1 << (b - a)) - 1) << a
    return bits


def _fit(reference, candidate, radius):
    size = reference.bit_length()
    if size < HZ * 4 or not candidate:
        return 0, 1, 0
    width = size // min(9, max(1, size // (60 * HZ)))
    mask = (1 << width) - 1
    points = []
    for start in range(0, size - width + 1, width):
        x = (reference >> start) & mask
        a = x.bit_count()
        if a in (0, width):
            continue

        def score(lag, start=start, a=a, x=x):
            shift = start - lag
            y = ((candidate >> shift) if shift >= 0 else (candidate << -shift)) & mask
            b = y.bit_count()
            denom = math.sqrt(a * b * (width - a) * (width - b))
            return (width * (x & y).bit_count() - a * b) / denom if denom else 0

        scores = [(score(i), i) for i in range(-radius, radius + 1)]
        peak, lag = max(scores, key=lambda p: (p[0], -abs(p[1])))
        other = max((s for s, i in scores if abs(i - lag) > HZ // 2), default=0)
        if peak > 0.18 and peak - other > 0.06:
            points.append(((start + width / 2 - lag) / HZ, lag / HZ, peak))
    if not points or len(points) < size // width / 2:
        return 0, 1, 0
    slope = (
        statistics.median([(b - y) / (a - x) for x, y, _ in points for a, b, _ in points if a > x])
        if len(points) >= 3
        else 0
    )
    offset = statistics.median(y - slope * x for x, y, _ in points)
    if abs(slope) > 0.02 or any(abs(y - offset - slope * x) > 0.2 for x, y, _ in points):
        return 0, 1, 0
    return offset, 1 + slope, statistics.median(p[2] for p in points)


def _fit_pieces(reference, cues, radius, jump=3 * HZ, step=0.5 * HZ, shortest=60 * HZ):
    """Offsets for subtitles made for another cut: [(first cue, offset, correlation)] in order.

    Breaks that were cut differently move everything after them. Each cue scores every offset by
    how well it covers speech there, and the best path through all cues is taken. A jump costs as
    much as `jump` steps of perfect agreement and a move to a neighbouring offset costs `step`,
    so only offsets that hold for a while pay off. `cues` are sorted (start, end) pairs.
    """
    if not cues:
        return []
    ends = [b[0] for b in cues[1:]] + [cues[-1][1]]
    # A cue stands for itself and the silence after it, but not for a whole long scene.
    spans = [(a, min(max(b, end), a + 10 * HZ)) for (a, b), end in zip(cues, ends, strict=True)]
    size = reference.bit_length()
    p = reference.bit_count() / max(1, size)
    talking_steps = sum(min(b - a, 10 * HZ) for a, b in cues)
    q = talking_steps / max(1, sum(b - a for a, b in spans))
    lags = range(-radius, radius + 1)
    total = [0.0] * len(lags)
    came = []
    for (a, b), (_, end) in zip(cues, spans, strict=True):
        width, talk = end - a, min(b, end) - a
        mask, talking = (1 << width) - 1, (1 << talk) - 1
        best = max(total)
        source = total.index(best)
        now, back = [], []
        for i, lag in enumerate(lags):
            value, origin = total[i], i
            for j in (i - 1, i + 1):
                if 0 <= j < len(total) and total[j] - step > value:
                    value, origin = total[j] - step, j
            if best - jump > value:
                value, origin = best - jump, source
            at = a + lag
            x = (reference >> at if at >= 0 else reference << -at) & mask
            # Covariance of "speech" and "subtitle shown", summed over the span.
            value += (x & talking).bit_count() - p * talk - q * x.bit_count() + p * q * width
            now.append(value)
            back.append(origin)
        total = now
        came.append(back)
    state = total.index(max(total))
    path = []
    for back in reversed(came):
        path.append(state)
        state = back[state]
    path.reverse()

    def correlation(first, last, lag):
        n = x1 = y1 = both = 0
        for (a, b), (_, end) in zip(cues[first:last], spans[first:last], strict=True):
            at, width, talk = a + lag, end - a, min(b, end) - a
            x = (reference >> at if at >= 0 else reference << -at) & ((1 << width) - 1)
            n, x1, y1 = n + width, x1 + x.bit_count(), y1 + talk
            both += (x & ((1 << talk) - 1)).bit_count()
        spread = math.sqrt(x1 * y1 * (n - x1) * (n - y1))
        return (n * both - x1 * y1) / spread if spread else 0.0

    # Neighbouring offsets belong to one piece; it gets their median.
    starts = [0] + [i for i in range(1, len(path)) if abs(path[i] - path[i - 1]) > 1]
    pieces = [
        [first, last, round(statistics.median(path[first:last])) - radius]
        for first, last in zip(starts, [*starts[1:], len(path)], strict=True)
    ]
    # Nobody cuts twice within a minute: a short piece is chance, so a neighbour takes it over.
    while len(pieces) > 1:
        lengths = [cues[last - 1][1] - cues[first][0] for first, last, _ in pieces]
        i = lengths.index(min(lengths))
        if lengths[i] >= shortest:
            break
        first, last, _ = pieces[i]
        near = [j for j in (i - 1, i + 1) if 0 <= j < len(pieces)]
        j = max(near, key=lambda j: correlation(first, last, pieces[j][2]))
        pieces[j][0], pieces[j][1] = min(first, pieces[j][0]), max(last, pieces[j][1])
        del pieces[i]
    return [(first, lag, correlation(first, last, lag)) for first, last, lag in pieces]


_TIME = re.compile(r"(\d+):(\d\d):(\d\d)([,.])(\d{2,3})")


def _pieces(reference, cues):
    """Pieces as [(start, offset)] in seconds, and the correlation over all of them."""
    found = _fit_pieces(reference, cues, HZ * 60)
    if not found:
        return [], 0
    ends = [first for first, _, _ in found[1:]] + [len(cues)]
    weight = [end - first for (first, _, _), end in zip(found, ends, strict=True)]
    confidence = sum(w * c for w, (_, _, c) in zip(weight, found, strict=True)) / len(cues)
    return [(cues[first][0] / HZ, lag / HZ) for first, lag, _ in found], confidence


def _seconds(m):
    h, minute, s, _, fraction = m.groups()
    return int(h) * 3600 + int(minute) * 60 + int(s) + float("0." + fraction)


def _cues(text):
    out = []
    for line in text.splitlines():
        if "-->" in line or line.startswith("Dialogue:"):
            pair = list(_TIME.finditer(line))
            if len(pair) >= 2:
                a, b = [round(_seconds(m) * HZ) for m in pair[:2]]
                if a < b <= 86400 * HZ:
                    out.append((a, b))
    return sorted(out)


def _anchors(text):
    bits = 0
    for a, b in _cues(text):
        bits |= ((1 << (b - a)) - 1) << a
    return bits


def _shift_pieces(text, pieces):
    """Move every cue by the offset of its piece. pieces: [(start in seconds, offset)]."""
    out = []
    for line in text.splitlines(True):
        first = _TIME.search(line)
        if first and ("-->" in line or line.startswith("Dialogue:")):
            start = _seconds(first)
            # Times were rounded to steps when the pieces were found.
            offset = [o for s, o in pieces if round(s * HZ) <= round(start * HZ)] or [pieces[0][1]]
            line = _shift(line, offset[-1], 1)
        out.append(line)
    return "".join(out)


def _shift(text, offset, scale):
    def replace(m):
        unit = 10 ** len(m[5])
        total, frac = divmod(max(0, round((_seconds(m) * scale + offset) * unit)), unit)
        minute, s = divmod(total, 60)
        h, minute = divmod(minute, 60)
        return f"{h:0{len(m[1])}}:{minute:02}:{s:02}{m[4]}{frac:0{len(m[5])}}"

    return "".join(
        _TIME.sub(replace, line, count=2) if "-->" in line or line.startswith("Dialogue:") else line
        for line in text.splitlines(True)
    )


def sync(series, source, episode, config):
    path = episode / config.get("_manifest", "manifest.json")
    manifest = json.loads(path.read_text())
    tracks = manifest["tracks"]
    original = _original(tracks, config["source_lang"])
    reference = voices = None
    warnings = []
    results = {}
    for track in tracks:
        if track is original or track["disposition"] == "dropped":
            continue
        key = str(track["id"])
        # Explicit reruns always measure original media, never a previous correction.
        if track.pop("sync", None):
            track.pop("replacement", None)
            track.pop("resync_s", None)
            if track["disposition"] == "resynced":
                track["disposition"] = "kept-as-is"
        if track["type"] == "audio":
            candidate = _activity(track)
            text = None
        elif track["type"] == "subtitle" and track["codec"] in (
            "ass",
            "ssa",
            "srt",
            "subrip",
            "mov_text",
            "webvtt",
        ):
            ext = "ass" if track["codec"] in ("ass", "ssa") else "srt"
            raw = episode / "work" / f"raw-{key}.{ext}"
            _ff(*_input(track), raw)
            text = raw.read_text()
            candidate = _anchors(text)
        else:
            continue
        if text is not None and speech.available():
            if voices is None:
                voices = _speech_bits(original, episode / "work")
            against = voices
        else:
            if reference is None:
                reference = _activity(original)
            against = reference
        offset, scale, confidence = _fit(against, candidate, HZ * 30)
        if text is not None and confidence < 0.25:
            pieces, confidence = _pieces(against, _cues(text))
            if confidence >= 0.25:
                track["sync"] = results[key] = dict(
                    offset_ms=round(pieces[0][1] * 1000),
                    confidence=round(confidence, 3),
                    method="piecewise" if len(pieces) > 1 else "constant",
                    pieces=pieces if len(pieces) > 1 else [],
                )
                if any(abs(offset) >= TOLERANCE_S for _, offset in pieces):
                    out = episode / "work" / f"sync-{key}.{ext}"
                    out.write_text(_shift_pieces(text, pieces))
                    track["replacement"] = str(out.resolve())
                    if track["disposition"] == "kept-as-is":
                        track["disposition"] = "resynced"
                if len(pieces) > 1:
                    found = f"{len(pieces)} parts, {pieces[0][1]:+.1f} to {pieces[-1][1]:+.1f} s"
                    message = f"Track {key} was made for another cut; realigned in {found}"
                    warnings.append(dict(kind="recut", severity="info", message=message))
                continue
        track["sync"] = results[key] = dict(
            method="linear",
            offset_ms=round(offset * 1000),
            drift_ppm=round((scale - 1) * 1e6),
            confidence=round(confidence, 3),
        )
        if confidence < 0.25:
            warnings.append(f"Track {key}: ambiguous alignment, retained unchanged")
            continue
        length = against.bit_length() / HZ
        if max(abs(offset), abs(offset + (scale - 1) * length)) < TOLERANCE_S:
            continue
        if text is not None:
            out = episode / "work" / f"sync-{key}.{ext}"
            out.write_text(_shift(text, offset, scale))
        else:
            out = episode / "work" / f"sync-{key}.mka"
            if abs(scale - 1) * length < TOLERANCE_S:
                # The packager moves the track, which keeps its quality and size.
                track["resync_s"] = round(offset + (scale - 1) * length / 2, 3)
                if track["disposition"] == "kept-as-is":
                    track["disposition"] = "resynced"
                continue
            else:
                delay = (
                    f"adelay={round(offset * 1000)}:all=1"
                    if offset >= 0
                    else f"atrim=start={-offset},asetpts=PTS-STARTPTS"
                )
                chain = f"aresample=async=1:first_pts=0,atempo={1 / scale},{delay}"
                _ff(*_input(track), "-af", chain, "-c:a", "aac", "-b:a", "192k", out)
        track["replacement"] = str(out.resolve())
        if track["disposition"] == "kept-as-is":
            track["disposition"] = "resynced"
    _save(path, manifest)
    return {"sync": results, "warnings": warnings}


def _transcribe(work, audio, settings, lang, cues=None):
    if settings.get("whisperx") == BUILTIN:
        lines = speech.transcribe(audio, lang, cues)
        if not lines:
            raise ValueError("No transcript segments")
        return lines
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        subprocess.run(
            [
                *settings.get("whisperx", ["whisperx"]),
                str(audio),
                "--language",
                lang,
                "--output_format",
                "json",
                "--output_dir",
                tmp,
                "--diarize",
            ],
            check=True,
        )
        segments = json.loads((Path(tmp) / (audio.stem + ".json")).read_text())["segments"]
    lines = [
        {k: s[k] for k in ("start", "end", "text", "speaker", "words") if k in s}
        for s in segments
        if s["text"].strip()
    ]
    if not lines:
        raise ValueError("No transcript segments")
    for line in lines:
        line.setdefault("speaker", "UNKNOWN")
    return lines


def separate(series, source, episode, config):
    work = episode / "work"
    settings = config.get("audio", {})
    tracks = json.loads((episode / config.get("_manifest", "manifest.json")).read_text())["tracks"]
    track = _original(tracks, config["source_lang"])
    lang = track["language"] if track["language"] != "und" else config["source_lang"]
    audio = work / "source.wav"
    _ff(*_input(track), "-af", "aresample=async=1:first_pts=0", "-ar", "44100", "-ac", "2", audio)
    if settings.get("demucs", True) and settings.get("demucs_command") == BUILTIN:
        vocals = work / "vocals.wav"
        speech.separate(audio, vocals, work / "accompaniment.wav")
        audio.unlink()
        audio = vocals
    elif settings.get("demucs", True):
        subprocess.run(
            [
                *settings.get("demucs_command", ["demucs"]),
                "-n",
                "htdemucs",
                "--two-stems",
                "vocals",
                "-o",
                str(work),
                str(audio),
            ],
            check=True,
        )
        stems = work / "htdemucs" / "source"
        (stems / "no_vocals.wav").replace(work / "accompaniment.wav")
        audio = stems / "vocals.wav"
    else:
        (work / "accompaniment.wav").unlink(missing_ok=True)
    _ff("-i", audio, "-ar", "16000", "-ac", "1", work / "speech.wav")
    return {"language": lang, "demucs": settings.get("demucs", True)}


def _spoken_cues(tracks, lang):
    """People's subtitles in the spoken language, the most complete ones if there are several."""
    found = [
        knowledge._subtitles(t)
        for t in tracks
        if t["type"] == "subtitle"
        and t["language"] == lang
        and not t.get("forced")
        and t.get("disposition") != "dropped"
        and t.get("codec") in knowledge._TEXT_SUBTITLES
    ]
    return max(found, key=lambda cues: sum(len(c["text"]) for c in cues), default=None)


def _respell(lines, spelling):
    """Give names that are misheard in several ways the one spelling chosen for the series."""
    for line in lines:
        for heard, name in spelling.items():
            line["text"] = re.sub(rf"\b{re.escape(heard)}\b", lambda _, n=name: n, line["text"])


def asr(series, source, episode, config):
    work = episode / "work"
    settings = config.get("audio", {})
    tracks = json.loads((episode / config.get("_manifest", "manifest.json")).read_text())["tracks"]
    track = _original(tracks, config["source_lang"])
    lang = track["language"] if track["language"] != "und" else config["source_lang"]
    if "separate" not in config.get("plan", []):
        separate(series, source, episode, config)
    lines = _transcribe(work, work / "speech.wav", settings, lang, _spoken_cues(tracks, lang))
    _respell(lines, settings.get("spelling", {}))
    warnings = []
    songs = 0
    if settings.get("whisperx") == BUILTIN:
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            mix = Path(tmp) / "mix.wav"
            sound = ["-af", "aresample=async=1:first_pts=0", "-ar", speech.RATE, "-ac", 1]
            _ff(*_input(track), *sound, mix)
            try:
                songs = speech.mark_songs(mix, work / "speech.wav", lines)
            except FileNotFoundError:  # models fetched before this one was needed
                message = "songs are treated as speech: run scripts/fetch-models.sh again"
                warnings.append(dict(kind="no_song_model", message=message))
    bases = {}
    for legacy in tracks:
        if (
            legacy["type"] == "audio"
            and legacy["disposition"] == "used-as-base"
            and legacy is not track
        ):
            sample = work / f"base-{legacy['id']}.wav"
            _ff(
                *_input(legacy),
                "-af",
                "aresample=async=1:first_pts=0",
                "-ar",
                "16000",
                "-ac",
                "1",
                sample,
            )
            language = legacy["language"] if legacy["language"] != "und" else lang
            bases[language] = _transcribe(work, sample, settings, language)
    _save(work / "base_dubs.json", bases)
    _save(work / "transcript.json", lines)
    _save(work / "segments.json", lines)
    return {"language": lang, "segments": len(lines), "songs": songs, "warnings": warnings}


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


def _reference_lines(spoken, everyone, sound, tmp):
    """The lines that show one voice best: long enough, spoken alone, and alike."""

    def alone(line):
        return not any(
            x is not line and x["start"] < line["end"] and line["start"] < x["end"]
            for x in everyone
        )

    longest = sorted(spoken, key=lambda x: x["start"] - x["end"])
    lines = [x for x in longest if x["end"] - x["start"] >= 1.5 and alone(x)][:24]
    if not lines:
        return longest[:4]
    vectors = []
    for line in lines:
        _ff("-ss", line["start"], "-t", line["end"] - line["start"], "-i", sound, tmp)
        vectors.append(speech.embedding(tmp))
    tmp.unlink()
    return [lines[i] for i in speech.one_voice(vectors, [x["end"] - x["start"] for x in lines])]


def _narrow(path):
    """Whether a reference was cut from the 16 kHz copy, as they were at first."""
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.getframerate() <= 16000
    except (FileNotFoundError, wave.Error, EOFError):
        return True


def diarize(series, source, episode, config):
    work = episode / "work"
    lines = json.loads((work / "segments.json").read_text())
    voices = series / "kb" / "voices"
    path = voices / "manifest.json"
    bank = json.loads(path.read_text()) if path.exists() else {}
    characters = bank.setdefault("characters", {})
    command = config.get("audio", {}).get("embedding_command")
    embedder = None
    matrix, mapping = {}, {}
    warnings = []
    if not command:
        warnings.append("No embedding_command, retaining episode-local speaker labels")
    else:
        for i, speaker in enumerate(sorted({line["speaker"] for line in lines} - {"UNKNOWN"})):
            # Several of the longest lines describe a voice better than one.
            spoken = [x for x in lines if x["speaker"] == speaker and not x.get("undubbed")]
            if command == BUILTIN:
                picked = _reference_lines(spoken, lines, work / "speech.wav", work / "line.wav")
            else:
                picked, duration = [], 0
                for line in sorted(spoken, key=lambda x: x["start"] - x["end"]):
                    if duration >= 10:
                        break
                    picked.append(line)
                    duration += line["end"] - line["start"]
            duration = sum(x["end"] - x["start"] for x in picked)
            if duration < 1:
                warnings.append(f"Short reference for {speaker}")
                continue
            clip = work / f"ref-{i}.wav"
            keep = "+".join(f"between(t,{x['start']},{x['end']})" for x in picked)
            cut = ["-af", f"aselect='{keep}',asetpts=N/SR/TB"]
            _ff("-i", work / "speech.wav", *cut, clip)
            stems = (work / "vocals.wav", work / "htdemucs" / "source" / "vocals.wav")
            full = next((x for x in stems if x.exists()), None)  # speech.wav has no treble
            if command == BUILTIN:
                vector = speech.embedding(clip)
            elif command == ["speechbrain"]:
                from speechbrain.inference.speaker import EncoderClassifier

                if embedder is None:
                    embedder = EncoderClassifier.from_hparams(
                        source="speechbrain/spkrec-ecapa-voxceleb"
                    )
                audio = embedder.load_audio(str(clip)).unsqueeze(0)
                vector = embedder.encode_batch(audio).detach().cpu().flatten().tolist()
            else:
                vector = json.loads(subprocess.check_output([*command, str(clip)]))
            if not math.isfinite(math.hypot(*vector)) or not math.hypot(*vector):
                raise ValueError("Invalid voice embedding")
            scores = {
                cid: _cos(vector, info["centroid"])
                for cid, info in characters.items()
                if info.get("centroid")
            }
            matrix[speaker] = scores
            best = max(scores, key=scores.get, default=None)
            if best and scores[best] >= bank.get("speaker_match_threshold", 0.6):
                mapping[speaker] = best
                ref = voices / characters[best]["reference_clips"][0]["path"]
                if full and _narrow(ref):
                    _ff("-i", full, *cut, "-ac", 1, ref)
            elif bank.get("auto_enroll_new_speakers", True):
                n = len(characters) + 1
                while f"CHAR_{n:03}" in characters:
                    n += 1
                cid = f"CHAR_{n:03}"
                ref = voices / cid / "ref_01.wav"
                ref.parent.mkdir(parents=True, exist_ok=True)
                if full:
                    _ff("-i", full, *cut, "-ac", 1, ref)
                else:
                    clip.replace(ref)
                characters[cid] = {
                    "centroid": vector,
                    "locked_after_episode": episode.name,
                    "reference_clips": [
                        {
                            "episode": episode.name,
                            "path": str(ref.relative_to(voices)),
                            "duration_s": duration,
                        }
                    ],
                }
                mapping[speaker] = cid
        _save(path, bank)
    for line in lines:
        line["speaker"] = mapping.get(line["speaker"], line["speaker"])
    _save(work / "similarity.json", matrix)
    _save(work / "transcript.json", lines)
    return {"speakers": mapping, "warnings": warnings}


def _mix(pending, pcm):
    """Mix one PCM line into audio still pending at its scheduled start."""
    samples = array("h", pcm)
    overlap = min(len(pending), len(samples))
    for i in range(overlap):
        pending[i] = max(-32768, min(32767, pending[i] + samples[i]))
    pending.extend(samples[overlap:])


@functools.cache
def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _clip_duration(path):
    """Check that the last declared PCM frame is readable before reusing a speech line."""
    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            if frames and wav.getframerate() > 0:
                wav.setpos(frames - 1)
                if len(wav.readframes(1)) == wav.getnchannels() * wav.getsampwidth():
                    return frames / wav.getframerate()
    except (FileNotFoundError, wave.Error, EOFError):
        pass
    return None


def _pcm(path, rate):
    """Decode a speech line to mono 16-bit samples."""
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path)]
    return subprocess.check_output([*command, "-ar", str(rate), "-ac", "1", "-f", "s16le", "-"])


def _faster(pcm, rate, tempo):
    raw = ["-f", "s16le", "-ar", str(rate), "-ac", "1"]
    command = ["ffmpeg", "-loglevel", "error", *raw, "-i", "-", "-af", f"atempo={tempo}", *raw, "-"]
    return subprocess.run(command, input=pcm, stdout=subprocess.PIPE, check=True).stdout


def _short_pauses(pcm, rate, keep=0.16):
    """Trim silent ends, and pauses to `keep` seconds.

    Cloned voices pause inside sentences for much longer than people do. FFmpeg's silenceremove
    keeps a different length in each version.
    """
    samples = array("h", pcm)
    step = rate // 50
    out = array("h")
    quiet = array("h")
    for i in range(0, len(samples), step):
        frame = samples[i : i + step]
        if max(max(frame), -min(frame)) < 330:  # -40 dB
            quiet.extend(frame)
            continue
        if out:
            half = round(rate * keep / 2)
            out.extend(quiet if len(quiet) <= 2 * half else quiet[:half] + quiet[-half:])
        quiet = array("h")
        out.extend(frame)
    return out.tobytes()


def _render(
    lines, lang, voices, characters, command, limit, tmp, output, kept, voice_model="chatterbox"
):
    model = None
    rate = 48000
    cursor = 0
    pending = array("h")
    warnings = []
    late = []  # (tempo needed, start) of lines that do not fit
    overlaps = []
    used = set()
    kept.mkdir(parents=True, exist_ok=True)
    references = {}
    for cid, info in characters.items():
        for clip in info.get("reference_clips", []):
            path = voices / clip["path"]
            if path.is_file():
                references[cid] = str(path)
                break
    fallback = next(iter(sorted(references)), None)

    ordered = sorted(lines, key=lambda x: x["start"])
    room = {id(ordered[-1]): 0.0} if ordered else {}
    for line, following in itertools.pairwise(ordered):
        room[id(line)] = following["start"] - line["start"] - 0.1

    def synthesize(line, reference, raw):
        nonlocal model
        if command and reference:
            if command == BUILTIN:
                if model is None:
                    model = speech.VOICES[voice_model]()
                model.say(line["text"], lang, reference, raw)
                return
            if command == ["chatterbox"]:
                import torch
                import torchaudio
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS

                if model is None:
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    model = ChatterboxMultilingualTTS.from_pretrained(device=device)
                audio = model.generate(line["text"], language_id=lang, audio_prompt_path=reference)
                torchaudio.save(str(raw), audio.cpu(), model.sr)
                return
            args = [*command, lang, reference, str(raw)]
        else:
            args = ["espeak-ng", "-v", lang, "-w", str(raw), "--stdin"]
        subprocess.run(args, input=line["text"], text=True, check=True)

    def render_line(line):
        duration = line["end"] - line["start"]
        if line["start"] >= 0 and duration > 0:  # it may run on into the silence that follows
            duration = max(duration, min(room[id(line)], duration + 1.5))
        if line["start"] < 0 or duration <= 0:
            raise ValueError("Invalid speech timing")
        speaker = line.get("speaker", "UNKNOWN")
        reference = references.get(speaker)
        if command and not reference:
            reference = references.get(fallback)
            voice = fallback or "espeak-ng"
            warnings.append(
                dict(
                    kind="fallback_voice",
                    at_s=line["start"],
                    message=f"{lang}: no reference for {speaker}, using {voice}",
                )
            )
        voice = _digest(reference) if command and reference else ""
        by = command
        if command == BUILTIN and voice_model != "chatterbox":
            by = [*command, voice_model, speech.VOICES[voice_model].steps]
        identity = json.dumps([lang, line["text"], voice, by])
        raw = kept / (hashlib.sha256(identity.encode()).hexdigest()[:32] + ".wav")
        used.add(raw)
        seconds = _clip_duration(raw)
        if seconds is None:
            clip = tmp / "clip.wav"
            shortest = math.inf
            # A cloned voice sometimes rambles on after the text; another try rarely does.
            tries = 3 if command == BUILTIN and reference else 1
            for attempt in range(1, tries + 1):
                clip.unlink(missing_ok=True)
                try:
                    synthesize(line, reference, clip)
                except ValueError:
                    if attempt < tries or shortest < math.inf:
                        continue
                    raise
                length = _clip_duration(clip)
                if length is None:
                    raise ValueError("Empty or incomplete speech clip")
                spoken = len(_short_pauses(_pcm(clip, rate), rate)) / 2 / rate
                if spoken < shortest:
                    shortest, seconds = spoken, length
                    clip.replace(raw)
                if spoken <= 1 + 0.13 * len(line["text"]):
                    break
        factor = seconds / duration
        pcm = _pcm(raw, rate)
        if factor > 1:
            pcm = _short_pauses(pcm, rate) or pcm
            factor = len(pcm) / 2 / rate / duration
        if factor > limit:
            late.append((factor, line["start"]))
        if factor > 1:
            pcm = _faster(pcm, rate, min(limit, factor))
        if not pcm:
            raise ValueError("Empty speech clip")
        return pcm

    with wave.open(str(output), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "NONE"))
        for done, line in enumerate(ordered):
            start = round(rate * line["start"])
            speech.report(done / len(ordered), f"speaking {lang}")
            try:
                pcm = render_line(line)
            except (
                subprocess.CalledProcessError,
                FileNotFoundError,
                wave.Error,
                EOFError,
                ValueError,
                RuntimeError,
            ) as error:
                warnings.append(
                    dict(
                        kind="speech_failed",
                        at_s=line["start"],
                        message=f"{lang}: skipped speech line ({error})",
                    )
                )
                continue

            # Commit samples only up to the next start. Even a long episode
            # needs just the tails of currently overlapping lines in memory.
            count = min(start - cursor, len(pending))
            if count:
                stream.writeframesraw(pending[:count])
                del pending[:count]
                cursor += count
            while cursor < start:
                gap = min(start - cursor, rate)
                stream.writeframesraw(bytes(2 * gap))
                cursor += gap
            if len(pending) > rate * 0.1:
                overlaps.append(line["start"])
            _mix(pending, pcm)
        stream.writeframesraw(pending)
    for old in set(kept.glob("*.wav")) - used:  # lines that have changed since
        old.unlink()
    if late:
        worst, at = max(late)
        message = (
            f"{lang}: {len(late)} of {len(ordered)} lines are too long for their time, "
            f"even at {limit}x tempo; the worst needs {worst:.1f}x"
        )
        warnings.append(dict(kind="tempo_capped", at_s=at, message=message))
    if overlaps:
        message = f"{lang}: {len(overlaps)} of {len(ordered)} lines start over the previous one"
        warnings.append(dict(kind="speech_overlap", at_s=overlaps[0], message=message))
    return bool(pending), warnings


def _undubbed(transcript, pad=0.25, shortest=0.5):
    """Where the original voices stay: songs, laughs and everything else between dubbed lines."""
    spans = []
    cursor = 0.0
    for line in sorted(transcript, key=lambda x: x["start"]):
        if not line.get("undubbed"):
            if line["start"] - pad - cursor >= shortest:
                spans.append((round(cursor, 2), round(line["start"] - pad, 2)))
            cursor = max(cursor, line["end"] + pad)
    return [*spans, (round(cursor, 2), 1e6)]


def tts(series, source, episode, config):
    work = episode / "work"
    settings = config.get("audio", {})
    command = settings.get("tts_command")
    voices = series / "kb" / "voices"
    path = voices / "manifest.json"
    chars = json.loads(path.read_text())["characters"] if path.exists() else {}
    output = work / "generated"
    output.mkdir(exist_ok=True)
    policy = config.get("audio_policy", {})
    tracks = json.loads((episode / config.get("_manifest", "manifest.json")).read_text())["tracks"]
    transcript = work / "transcript.json"
    original = _undubbed(json.loads(transcript.read_text())) if transcript.exists() else []
    created = []
    failed = []
    warnings = []
    for lang in config["target_langs"]:
        if lang not in ("en", "ru", "sv"):
            raise ValueError(f"Unknown language {lang}")
        if not policy.get("overwrite_existing_dub") and any(
            t["type"] == "audio" and t["language"] == lang and t["disposition"] != "dropped"
            for t in tracks
        ):
            (output / f"{lang}.wav").unlink(missing_ok=True)
            continue
        if not command and not settings.get("preview_espeak"):
            raise ValueError("Set audio.tts_command or enable audio.preview_espeak")
        lines = json.loads((work / f"{lang}.json").read_text())
        with tempfile.TemporaryDirectory(dir=work) as directory:
            tmp = Path(directory)
            voice = tmp / "speech.wav"
            rendered, issues = _render(
                lines,
                lang,
                voices,
                chars,
                command,
                policy.get("max_tts_tempo_stretch", 1.15),
                tmp,
                voice,
                work / "speech_lines" / lang,
                settings.get("tts_models", {}).get(lang, "chatterbox"),
            )
            warnings.extend(issues)
            if not rendered:
                reason = issues[-1]["message"] if issues else "empty script"
                message = f"No {lang} speech synthesized: {reason}"
                warnings.append(dict(kind="missing_dub", at_s=0, message=message))
                failed.append(message)
                continue
            bed = work / "accompaniment.wav"
            if bed.exists() and {"separate", "asr"}.intersection(config.get("plan", ["asr"])):
                graph = "[0:a][1:a]"
                if policy.get("duck_accompaniment", True):
                    graph = (
                        "[1:a]asplit[voice][key];[key]apad[side];"
                        "[0:a][side]sidechaincompress=threshold=0.03:ratio=6[bed];"
                        "[bed][voice]"
                    )
                inputs = ["-i", bed, "-i", voice]
                if original and (work / "vocals.wav").exists():
                    inputs += ["-i", work / "vocals.wav"]
                    kept = "+".join(f"between(t,{a},{b})" for a, b in original)
                    graph = f"[2:a]volume=0:enable='not({kept})'[kept];{graph}[kept]"
                count = len(inputs) // 2
                graph += f"amix=inputs={count}:normalize=0,alimiter"
                _ff(*inputs, "-filter_complex", graph, tmp / "mix.wav")
                voice = tmp / "mix.wav"
            else:
                warnings.append(
                    dict(
                        kind="missing_accompaniment",
                        at_s=0,
                        message=f"{lang}: no accompaniment. Enable Demucs for background audio.",
                    )
                )
            voice.replace(output / f"{lang}.wav")
        created.append(lang)
    if failed and not created:
        raise ValueError("; ".join(failed))
    return {"generated": created, "preview": not bool(command), "warnings": warnings}
