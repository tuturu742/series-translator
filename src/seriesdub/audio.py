"""Audio passes. External model processes run without shell expansion."""

import json
import math
import re
import statistics
import subprocess
import tempfile
import wave
from array import array
from pathlib import Path


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def _ff(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *map(str, args)], check=True)


def _input(track):
    return (
        ["-i", track["replacement"], "-map", "0:0"]
        if track.get("replacement")
        else ["-i", track["path"], "-map", f"0:{track['index']}"]
    )


def _original(tracks, lang):
    audio = [t for t in tracks if t["type"] == "audio" and t["disposition"] != "dropped"]
    if not audio:
        raise ValueError("No audio reference track")
    return min(audio, key=lambda t: (not t.get("embedded", True), t["language"] != lang))


# Speech activity proxy, one bit per 50 ms. Integer operations correlate
# full episodes without adding a numerical runtime to the orchestrator.
HZ = 20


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


_TIME = re.compile(r"(\d+):(\d\d):(\d\d)([,.])(\d{2,3})")


def _seconds(m):
    h, minute, s, _, fraction = m.groups()
    return int(h) * 3600 + int(minute) * 60 + int(s) + float("0." + fraction)


def _anchors(text):
    bits = 0
    for line in text.splitlines():
        if "-->" in line or line.startswith("Dialogue:"):
            pair = list(_TIME.finditer(line))
            if len(pair) >= 2:
                a, b = [round(_seconds(m) * HZ) for m in pair[:2]]
                if a < b <= 86400 * HZ:
                    bits |= ((1 << (b - a)) - 1) << a
    return bits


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
    reference = None
    warnings = []
    results = {}
    for track in tracks:
        if track is original or track["disposition"] == "dropped":
            continue
        key = str(track["id"])
        # Explicit reruns always measure original media, never a previous correction.
        if track.pop("sync", None):
            track.pop("replacement", None)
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
        if reference is None:
            reference = _activity(original)
        offset, scale, confidence = _fit(reference, candidate, HZ * 30)
        track["sync"] = results[key] = dict(
            offset_ms=round(offset * 1000),
            drift_ppm=round((scale - 1) * 1e6),
            confidence=round(confidence, 3),
        )
        if confidence < 0.25:
            warnings.append(f"Track {key}: ambiguous alignment, retained unchanged")
            continue
        if not offset and scale == 1:
            continue
        if text is not None:
            out = episode / "work" / f"sync-{key}.{ext}"
            out.write_text(_shift(text, offset, scale))
        else:
            out = episode / "work" / f"sync-{key}.flac"
            delay = (
                f"adelay={round(offset * 1000)}:all=1"
                if offset >= 0
                else f"atrim=start={-offset},asetpts=PTS-STARTPTS"
            )
            _ff(
                *_input(track),
                "-af",
                f"aresample=async=1:first_pts=0,atempo={1 / scale},{delay}",
                out,
            )
        track["replacement"] = str(out.resolve())
        if track["disposition"] == "kept-as-is":
            track["disposition"] = "resynced"
    _save(path, manifest)
    return {"sync": results, "warnings": warnings}


def _transcribe(work, speech, settings, lang):
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        subprocess.run(
            [
                *settings.get("whisperx", ["whisperx"]),
                str(speech),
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
        segments = json.loads((Path(tmp) / (speech.stem + ".json")).read_text())["segments"]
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
    if settings.get("demucs", True):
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


def asr(series, source, episode, config):
    work = episode / "work"
    settings = config.get("audio", {})
    tracks = json.loads((episode / config.get("_manifest", "manifest.json")).read_text())["tracks"]
    track = _original(tracks, config["source_lang"])
    lang = track["language"] if track["language"] != "und" else config["source_lang"]
    if "separate" not in config.get("plan", []):
        separate(series, source, episode, config)
    lines = _transcribe(work, work / "speech.wav", settings, lang)
    bases = {}
    for legacy in tracks:
        if (
            legacy["type"] == "audio"
            and legacy["disposition"] == "used-as-base"
            and legacy is not track
        ):
            speech = work / f"base-{legacy['id']}.wav"
            _ff(
                *_input(legacy),
                "-af",
                "aresample=async=1:first_pts=0",
                "-ar",
                "16000",
                "-ac",
                "1",
                speech,
            )
            language = legacy["language"] if legacy["language"] != "und" else lang
            bases[language] = _transcribe(work, speech, settings, language)
    _save(work / "base_dubs.json", bases)
    _save(work / "transcript.json", lines)
    _save(work / "segments.json", lines)
    return {"language": lang, "segments": len(lines)}


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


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
            line = max(
                (s for s in lines if s["speaker"] == speaker), key=lambda s: s["end"] - s["start"]
            )
            duration = min(12, line["end"] - line["start"])
            if duration < 1:
                warnings.append(f"Short reference for {speaker}")
                continue
            clip = work / f"ref-{i}.wav"
            _ff("-ss", line["start"], "-i", work / "speech.wav", "-t", duration, clip)
            if command == ["speechbrain"]:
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
            if best and scores[best] >= bank.get("speaker_match_threshold", 0.72):
                mapping[speaker] = best
            elif bank.get("auto_enroll_new_speakers", True):
                n = len(characters) + 1
                while f"CHAR_{n:03}" in characters:
                    n += 1
                cid = f"CHAR_{n:03}"
                ref = voices / cid / "ref_01.wav"
                ref.parent.mkdir(parents=True, exist_ok=True)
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


def _render(lines, lang, voices, characters, command, limit, tmp, output):
    model = None
    rate = 24000
    cursor = 0
    pending = array("h")
    warnings = []
    references = {}
    for cid, info in characters.items():
        for clip in info.get("reference_clips", []):
            path = voices / clip["path"]
            if path.is_file():
                references[cid] = str(path)
                break
    fallback = next(iter(sorted(references)), None)

    def synthesize(line, raw):
        nonlocal model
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
        if command and reference:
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
        if line["start"] < 0 or duration <= 0:
            raise ValueError("Invalid speech timing")
        raw = tmp / "clip.wav"
        raw.unlink(missing_ok=True)
        synthesize(line, raw)
        with wave.open(str(raw), "rb") as wav:
            factor = wav.getnframes() / wav.getframerate() / duration
        if factor > limit:
            warnings.append(
                dict(
                    kind="tempo_capped",
                    at_s=line["start"],
                    message=f"{lang}: needs {factor:.2f}x tempo, capped at {limit}x",
                )
            )
        pcm = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                str(raw),
                "-af",
                f"atempo={min(limit, max(1, factor))}",
                "-ar",
                str(rate),
                "-ac",
                "1",
                "-f",
                "s16le",
                "-",
            ]
        )
        if not pcm:
            raise ValueError("Empty speech clip")
        return pcm

    with wave.open(str(output), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "NONE"))
        for line in sorted(lines, key=lambda x: x["start"]):
            start = round(rate * line["start"])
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
                warnings.append(
                    dict(
                        kind="speech_overlap",
                        at_s=line["start"],
                        message=f"{lang}: mixed overlapping speech",
                    )
                )
            _mix(pending, pcm)
        stream.writeframesraw(pending)
    return bool(pending), warnings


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
            speech = tmp / "speech.wav"
            rendered, issues = _render(
                lines,
                lang,
                voices,
                chars,
                command,
                policy.get("max_tts_tempo_stretch", 1.15),
                tmp,
                speech,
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
                _ff(
                    "-i",
                    bed,
                    "-i",
                    speech,
                    "-filter_complex",
                    graph + "amix=inputs=2:normalize=0,alimiter=latency=1",
                    tmp / "mix.wav",
                )
                speech = tmp / "mix.wav"
            else:
                warnings.append(
                    dict(
                        kind="missing_accompaniment",
                        at_s=0,
                        message=f"{lang}: no accompaniment. Enable Demucs for background audio.",
                    )
                )
            speech.replace(output / f"{lang}.wav")
        created.append(lang)
    if failed and not created:
        raise ValueError("; ".join(failed))
    return {"generated": created, "preview": not bool(command), "warnings": warnings}
