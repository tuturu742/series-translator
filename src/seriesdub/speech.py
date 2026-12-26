"""Speech models, run inside the speech worker image: see workers/speech_worker/Containerfile.

Nothing here is imported unless a worker is configured to use the built-in models. Audio goes in
and out through soundfile, because recent torchaudio needs another package for files.
"""

import difflib
import functools
import itertools
import json
import os
import re
from pathlib import Path

RATE = 16000
WHISPER = {"sv": "KBLab/kb-whisper-large"}  # trained by the Swedish national library
WHISPER_DEFAULT = "openai/whisper-large-v3"
SPEAKER_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
SOUND_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"

MAX_LINE_S = 6.5
MAX_LINE_CHARS = 84  # two subtitle lines


def available() -> bool:
    import importlib.util

    return all(importlib.util.find_spec(m) for m in ("torch", "silero_vad", "soundfile"))


def report(fraction: float, message: str) -> None:
    print(json.dumps({"progress": fraction, "message": message}), flush=True)


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _load(path: Path):
    import soundfile

    audio, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    if rate != RATE:
        raise ValueError(f"{path.name}: expected {RATE} Hz, found {rate}")
    return audio.mean(axis=1)


def _snapshot(repo: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, local_files_only=True)


# --- voice activity -------------------------------------------------------------------------


def voice_activity(path: Path) -> list[tuple[float, float]]:
    """Start and end in seconds of every stretch of speech in a 16 kHz file."""
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    torch.set_num_threads(1)  # its small steps get slower with more
    found = get_speech_timestamps(
        torch.from_numpy(_load(path)),
        load_silero_vad(),
        sampling_rate=RATE,
        min_silence_duration_ms=200,
        speech_pad_ms=60,
    )
    return [(s["start"] / RATE, s["end"] / RATE) for s in found]


def loud_voices(audio, speech, weakest=20, gap=0.4, shortest=0.3):
    """`speech` and every other stretch where the separated vocals are as loud as talk is.

    The detector knows ordinary talk; it misses much of what is shouted, half sung or squeaked,
    which in a cartoon can be half of all lines.
    """
    import numpy as np

    if not speech:
        return speech
    step = RATE // 20
    frames = audio[: len(audio) // step * step].reshape(-1, step)
    level = 20 * np.log10(np.sqrt((frames**2).mean(axis=1)) + 1e-6)
    talk = np.zeros(len(level), bool)
    for a, b in speech:
        talk[int(a * 20) : int(b * 20)] = True
    if not talk.any():
        return speech
    loud = level >= np.percentile(level[talk], weakest)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], loud.astype(int), [0]])))
    found = [(a / 20, b / 20) for a, b in edges.reshape(-1, 2)]
    joined = []
    for a, b in sorted([*found, *speech]):
        if joined and a - joined[-1][1] < gap:
            joined[-1][1] = max(b, joined[-1][1])
        else:
            joined.append([a, b])
    return [(a, b) for a, b in joined if b - a >= shortest]


# --- vocals and accompaniment ---------------------------------------------------------------


def separate(source: Path, vocals: Path, rest: Path) -> None:
    """Split a 44.1 kHz stereo file with Demucs, a minute at a time to bound memory."""
    import numpy as np
    import soundfile
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs").to(_device()).eval()
    voice = model.sources.index("vocals")
    rate = model.samplerate
    block, margin = 60 * rate, 2 * rate
    with (
        soundfile.SoundFile(str(source)) as f,
        soundfile.SoundFile(str(vocals), "w", rate, 2, "PCM_16") as out_v,
        soundfile.SoundFile(str(rest), "w", rate, 2, "PCM_16") as out_r,
    ):
        if f.samplerate != rate or f.channels != 2:
            raise ValueError("Demucs input must be 44.1 kHz stereo")
        for start in range(0, f.frames, block):
            report(start / f.frames, "separating vocals")
            first = max(0, start - margin)
            f.seek(first)
            mix = f.read(start - first + block + margin, dtype="float32", always_2d=True)
            if not np.any(mix):
                stem = np.zeros_like(mix)
            else:
                x = torch.from_numpy(mix.T.copy())
                mean, std = x.mean(), x.std() + 1e-8
                with torch.inference_mode():
                    y = apply_model(model, ((x - mean) / std)[None], device=_device())[0, voice]
                stem = (y.cpu() * std).numpy().T
            keep = slice(start - first, start - first + min(block, f.frames - start))
            out_v.write(np.clip(stem[keep], -1, 1))
            out_r.write(np.clip(mix[keep] - stem[keep], -1, 1))


# --- transcription --------------------------------------------------------------------------


def _windows(speech: list[tuple[float, float]], limit: float = 28.0) -> list[tuple[float, float]]:
    """Group stretches of speech into windows short enough for Whisper, cutting in silence."""
    out: list[tuple[float, float]] = []
    for start, end in speech:
        while end - start > limit:  # talk without a pause: cut it
            out.append((start, start + limit))
            start += limit
        if out and end - out[-1][0] <= limit and start - out[-1][1] < 3:
            out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def _words(audio, speech, language: str) -> list[dict]:
    import torch
    from transformers import pipeline

    repo = WHISPER.get(language, WHISPER_DEFAULT)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=_snapshot(repo),
        torch_dtype=torch.float16 if _device() == "cuda" else torch.float32,
        device=_device(),
        model_kwargs={"attn_implementation": "eager"},  # word times come from the attention
    )
    windows = _windows(speech)
    clips = (
        {"raw": audio[int(a * RATE) : int(b * RATE)], "sampling_rate": RATE} for a, b in windows
    )
    options = {"language": language, "task": "transcribe"}
    words = []
    results = pipe(clips, batch_size=8, return_timestamps="word", generate_kwargs=options)
    for n, ((start, end), result) in enumerate(zip(windows, results)):  # noqa: B905
        report(n / len(windows), "transcribing")
        for chunk in result["chunks"]:
            a, b = chunk["timestamp"]
            a = min(start + (a or 0), end)
            b = min(start + b, end) if b is not None else end
            if chunk["text"].strip():
                words.append({"text": chunk["text"], "start": a, "end": max(a, b)})
    return words


def fit_to_speech(words: list[dict], speech: list[tuple[float, float]]) -> list[dict]:
    """Take pauses out of word times: Whisper lets a word last until the next one starts."""
    out = []
    first = 0
    for w in words:
        while first < len(speech) and speech[first][1] <= w["start"]:
            first += 1
        # A little slack, because the detector may miss a soft beginning or ending.
        inside = [
            (max(a - 0.05, w["start"]), min(b + 0.05, w["end"]))
            for a, b in speech[first : first + 8]
            if a < w["end"] and b > w["start"]
        ]
        if inside:
            a, b = max(inside, key=lambda x: x[1] - x[0])
            w = {**w, "start": a, "end": b}
        out.append(w)
    return out


def _ends(word: dict) -> bool:
    return word["text"].rstrip().endswith((".", "?", "!", "…"))


def rejoin(words: list[dict], pause: float = 0.7) -> list[dict]:
    """Move a sentence's first word up to its second one, across a pause.

    Whisper often times the first word right after the previous sentence, long before it is said.
    """
    out = list(words)
    for i, (w, following) in enumerate(itertools.pairwise(words)):
        if (
            (i == 0 or _ends(words[i - 1]))
            and not w["text"].rstrip().endswith((".", "?", "!", "…", ","))
            and following["text"].strip()[:1].islower()
            and following["start"] - w["end"] > pause
        ):
            length = min(0.3, w["end"] - w["start"])
            out[i] = {**w, "start": following["start"] - length, "end": following["start"]}
    return out


def _text(words: list[dict]) -> str:
    return " ".join("".join(w["text"] for w in words).split())


_CAPTIONS = {"", "musik", "music", "музыка"}  # what Whisper writes when nobody speaks
_CRIES = set("a ah aha ahh aj eh ehh ha haha hehe hihi hm hmm hmmm mm mmm mhm o oh ohh oj uh uhh "
             "um wow å åh ä äh ö öh а ага ах ой ох у ух э эй эх хм м".split())  # fmt: skip


def is_cry(text: str) -> bool:
    """Laughs, sighs and shouts without words, which nobody needs to translate or say again."""
    heard = re.findall(r"\w+", text.lower())
    return bool(heard) and all(w in _CRIES or re.search(r"([^\W\d])\1\1", w) for w in heard)


def sentences(words: list[dict], pause: float = 0.7) -> list[list[dict]]:
    out: list[list[dict]] = []
    for w in words:
        last = out[-1][-1] if out else None
        if last is None or _ends(last) or w["start"] - last["end"] > pause:
            out.append([])
        out[-1].append(w)
    return out


def _too_long(words: list[dict]) -> bool:
    chars = len("".join(w["text"] for w in words).strip())
    return words[-1]["end"] - words[0]["start"] > MAX_LINE_S or chars > MAX_LINE_CHARS


def _split(words: list[dict]) -> list[list[dict]]:
    """Cut a sentence that is too long for a subtitle, at a comma near its middle if possible."""
    if not _too_long(words) or len(words) < 2:
        return [words]
    middle = len(words) / 2
    commas = [i + 1 for i, w in enumerate(words[:-1]) if w["text"].rstrip().endswith((",", ";"))]
    near = [i for i in commas if len(words) / 4 <= i <= 3 * len(words) / 4]
    cut = min(near, key=lambda i: abs(i - middle)) if near else round(middle)
    return _split(words[:cut]) + _split(words[cut:])


def lines(words: list[dict], speaker_at) -> list[dict]:
    """Subtitle-sized lines with one speaker each. speaker_at(start, end) names the speaker."""
    out: list[dict] = []
    for sentence in sentences(words):
        speaker = speaker_at(sentence[0]["start"], sentence[-1]["end"])
        cry = is_cry(_text(sentence))
        for part in _split(sentence):
            last = out[-1] if out else None
            if (
                last
                and last["speaker"] == speaker
                and last.get("undubbed", False) == cry
                and part[0]["start"] - last["words"][-1]["end"] < 0.4
                and not _too_long(last["words"] + part)
            ):
                last["words"] += part
            else:
                kept = {"undubbed": True} if cry else {}
                out.append({"speaker": speaker, "words": list(part), **kept})
    for line in out:
        w = line["words"]
        line["start"], line["end"] = round(w[0]["start"], 3), round(w[-1]["end"], 3)
        line["end"] = max(line["end"], round(line["start"] + 0.2, 3))
        line["text"] = _text(w)
        del line["words"]
    return out


_NOT_SPOKEN = re.compile(r"<[^>]*>|\{[^}]*\}|\[[^\]]*\]|\([^)]*\)|[♪♫#]")
_LABEL = re.compile(r"^\s*[-–—]?\s*(?:[A-ZÅÄÖА-ЯЁ][A-ZÅÄÖА-ЯЁ0-9 .']+:)?\s*")


def _key(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def correct(words: list[dict], cues: list[dict]) -> tuple[list[dict], int]:
    """Fix misheard words, names and punctuation with subtitles in the spoken language.

    Only for subtitles that follow the speech word for word; shortened ones change nothing.
    Word times are kept. Returns the words and how many of them were replaced.
    """
    theirs = []
    for cue in cues:
        text = _NOT_SPOKEN.sub(" ", cue["text"])
        for line in text.splitlines():
            for token in _LABEL.sub("", line, count=1).split():
                if _key(token):
                    theirs.append((token, cue["start"], cue["end"]))
                elif theirs and token in {"...", "…", "?", "!"}:
                    theirs[-1] = (theirs[-1][0] + token, *theirs[-1][1:])
    shouted = sum(t.isupper() for t, _, _ in theirs) > len(theirs) / 2
    a, b = [_key(w["text"]) for w in words], [_key(t) for t, _, _ in theirs]
    blocks = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    if sum(i2 - i1 for tag, i1, i2, _, _ in blocks if tag == "equal") < 0.6 * len(words):
        return words, 0

    def written(token: str, heard: str) -> str:
        if shouted:
            token = token.lower()
            if heard[:1].isupper():
                token = token[:1].upper() + token[1:]
        return token

    out, replaced = [], 0
    for tag, i1, i2, j1, j2 in blocks:
        mine, other = words[i1:i2], theirs[j1:j2]
        if tag == "equal":
            for w, (token, s, e) in zip(mine, other, strict=True):
                if not s - 2 <= w["start"] <= e + 2:
                    out.append(w.copy())
                    continue
                heard = w["text"].strip()
                out.append({**w, "text": " " + written(token, heard)})
        elif (
            tag == "replace"
            and max(len(mine), len(other)) <= 4
            and all(s - 2 <= w["start"] <= e + 2 for w in mine for _, s, e in other)
        ):
            start, end = mine[0]["start"], mine[-1]["end"]
            for n, (token, _, _) in enumerate(other):
                heard = mine[min(n, len(mine) - 1)]["text"].strip()
                times = {
                    "start": start + (end - start) * n / len(other),
                    "end": start + (end - start) * (n + 1) / len(other),
                }
                if len(mine) == len(other):
                    times = {"start": mine[n]["start"], "end": mine[n]["end"]}
                out.append({"text": " " + written(token, heard), **times})
            replaced += len(mine)
        else:
            out.extend(w.copy() for w in mine)
    if shouted:  # lower case came from what was heard, where sentences ended elsewhere
        for before, w in itertools.pairwise(out):
            if before["text"].rstrip('"').endswith((".", "?", "!")):
                text = w["text"].lstrip()
                w["text"] = " " + text[:1].upper() + text[1:]
    return out, replaced


def transcribe(path: Path, language: str, cues: list[dict] | None = None) -> list[dict]:
    """Lines of {start, end, text, speaker}; speakers are numbered within this file."""
    audio = _load(path)
    speech = voice_activity(path)
    if not speech:
        return []
    speech = loud_voices(audio, speech)
    words = fit_to_speech(_words(audio, speech, language), speech)
    if cues:
        words, replaced = correct(words, cues)
        print(f"{replaced} words corrected with subtitles", flush=True)
    said = [s for s in sentences(rejoin(words)) if _text(s).strip(" .!").lower() not in _CAPTIONS]
    return lines(list(itertools.chain(*said)), _speakers(audio, speech))


# --- songs ----------------------------------------------------------------------------------


def mark_songs(mix: Path, vocals: Path, lines: list[dict]) -> int:
    """Set `undubbed` on lines that are sung to music; returns how many."""
    sounds, voices = _load(mix), _load(vocals)

    def around(audio, line):
        middle = (line["start"] + line["end"]) / 2
        return audio[int(max(0, middle - 2.5) * RATE) : int((middle + 2.5) * RATE)]

    maybe = [
        line
        for line, (talk, music, _) in zip(
            lines, _sound_scores([around(sounds, x) for x in lines]), strict=True
        )
        if talk < 0.28 and music > 0.4 and line["end"] - line["start"] > 1.5  # not a shout
    ]
    # Talk over loud music looks the same, but its separated voice holds no tune.
    found = 0
    scores = _sound_scores([around(voices, x) for x in maybe])
    for line, (_, music, singing) in zip(maybe, scores, strict=True):
        if max(music, singing) > 0.05:
            line["undubbed"] = True
            found += 1
    return found


def _sound_scores(clips: list) -> list[tuple[float, float, float]]:
    """How much each clip sounds like talk, music and singing."""
    import torch
    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    if not clips:
        return []
    torch.set_num_threads(os.cpu_count() // 2 or 1)
    folder = _snapshot(SOUND_MODEL)
    extract = AutoFeatureExtractor.from_pretrained(folder)
    # Ten times quicker on Strix Halo than the default attention at full precision.
    kind = torch.float16 if _device() == "cuda" else torch.float32
    model = ASTForAudioClassification.from_pretrained(folder, attn_implementation="eager")
    model = model.to(_device(), kind).eval()
    ids = model.config.label2id
    singing = [i for name, i in ids.items() if "singing" in name.lower() or name == "Choir"]
    singing = [i for i in singing if i != ids.get("Singing bowl")]
    out = []
    for i in range(0, len(clips), 16):
        report(i / len(clips), "looking for songs")
        x = extract(clips[i : i + 16], sampling_rate=RATE, return_tensors="pt")
        with torch.inference_mode():
            y = torch.sigmoid(model(x["input_values"].to(_device(), kind)).logits.float()).cpu()
        out += [
            (float(row[ids["Speech"]]), float(row[ids["Music"]]), float(row[singing].max()))
            for row in y
        ]
    return out


# --- speakers -------------------------------------------------------------------------------


@functools.cache
def _encoder():
    """On the CPU: it is small, and a GPU would compile kernels for longer than this takes."""
    import torchaudio

    if not hasattr(torchaudio, "list_audio_backends"):  # gone from 2.9; SpeechBrain still asks
        torchaudio.list_audio_backends = lambda: ["soundfile"]
    from speechbrain.inference.speaker import EncoderClassifier

    return EncoderClassifier.from_hparams(
        source=_snapshot(SPEAKER_MODEL), savedir="/tmp/ecapa", run_opts={"device": "cpu"}
    )


def _embed(clips: list):
    """Unit-length embeddings of equally long clips."""
    import numpy as np
    import torch

    torch.set_num_threads(os.cpu_count() // 2 or 1)
    out = []
    for i in range(0, len(clips), 64):
        with torch.inference_mode():
            batch = torch.from_numpy(np.stack(clips[i : i + 64]))
            out.append(_encoder().encode_batch(batch).squeeze(1).cpu().numpy())
    x = np.concatenate(out)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def embedding(path: Path) -> list[float]:
    """The voice in a file: the average over windows like those used to tell speakers apart."""
    import numpy as np

    audio, n = _load(path), int(1.5 * RATE)
    starts = range(0, max(1, len(audio) - n + 1), n // 2)
    mean = _embed([np.resize(audio[i : i + n], n) for i in starts]).mean(axis=0)
    return (mean / np.linalg.norm(mean)).tolist()


def _speakers(audio, speech, size=1.5, step=0.75, distance=0.7, margin=0.1):
    """Cluster short windows of speech by voice; returns a function naming who speaks when."""
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering

    spans = []
    for a, b in speech:
        starts = np.arange(a, max(a, b - size) + 1e-6, step)
        spans += [(s, min(s + size, b)) for s in starts if min(s + size, b) - s >= 0.5]
    n = int(size * RATE)
    if len(spans) < 2:
        return lambda start, end: "SPEAKER_00"
    # Repeat clips shorter than a window instead of padding them: silence is not a voice.
    clips = [np.resize(audio[int(a * RATE) : int(b * RATE)], n) for a, b in spans]
    report(0.95, "telling speakers apart")
    x = _embed(clips)
    labels = AgglomerativeClustering(
        n_clusters=None, distance_threshold=distance, metric="cosine", linkage="average"
    ).fit_predict(x)
    # Clustering splits a voice that is sometimes loud, tired or on the phone.
    labels = _merge_voices(x, labels)
    # A voice heard for only a few seconds is usually a shout or noise from someone known.
    ids, counts = np.unique(labels, return_counts=True)
    large = [i for i, c in zip(ids, counts) if c * step >= 6] or [ids[counts.argmax()]]  # noqa: B905
    centers = np.stack([x[labels == i].mean(axis=0) for i in large])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    names = (x @ centers.T).argmax(axis=1)
    mid = np.array([(a + b) / 2 for a, b in spans])

    def speaker_at(start: float, end: float) -> str:
        inside = names[(mid >= start) & (mid <= end)]
        if not len(inside):
            inside = names[[np.abs(mid - (start + end) / 2).argmin()]]
        usual = np.bincount(inside).argmax()
        # In a quick exchange the windows cover several people, so ask the line itself too. It is
        # often short and unsure, hence the margin.
        starts = np.arange(start, max(start, end - size) + 1e-6, step)
        own = [audio[int(s * RATE) : int(min(s + size, end) * RATE)] for s in starts]
        own = [np.resize(clip, n) for clip in own if len(clip) >= 0.3 * RATE]
        if own:
            scores = _embed(own).mean(axis=0) @ centers.T
            if scores.max() - scores[usual] > margin:
                usual = scores.argmax()
        return f"SPEAKER_{usual:02d}"

    return speaker_at


def _merge_voices(x, labels, alike: float = 0.6):
    """Join the most similar pair of clusters until no two averages are `alike`."""
    import numpy as np

    labels = labels.copy()
    while len(ids := np.unique(labels)) > 1:
        centers = np.stack([x[labels == i].mean(axis=0) for i in ids])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        scores = centers @ centers.T
        np.fill_diagonal(scores, -1)
        a, b = divmod(int(scores.argmax()), len(ids))
        if scores[a, b] < alike:
            break
        labels[labels == ids[b]] = ids[a]
    return labels


# --- voice cloning --------------------------------------------------------------------------

_SILERO_VOWEL = re.compile(r"\+([аеиоуыэюяАЕИОУЫЭЮЯ])")
_SILERO_YO = re.compile(r"\+([ёЁ])")
_WORD = re.compile(r"[\w\u0301+-]+")


def format_silero_stress(text: str) -> str:
    """Convert Silero's leading `+` stress marker to Chatterbox's combining acute (`\\u0301`).

    `ё`/`Ё` is inherently stressed in Russian and left without `\\u0301` so NFKD does not
    emit two combining marks (`\\u0308\\u0301`). Literal `+` before digits or spaces is kept.
    """
    text = _SILERO_YO.sub(r"\1", text)
    return _SILERO_VOWEL.sub("\\1\u0301", text)


@functools.cache
def _ru_accentor():
    """Load the bundled MIT-licensed Silero Russian stress + homograph model, if installed."""
    try:
        import torch

        threads = torch.get_num_threads()
        try:
            from silero_stress import load_accentor

            return load_accentor()
        finally:
            torch.set_num_threads(threads)
    except ImportError:
        return None


def stress_russian(text: str) -> str:
    """Place combining-acute stress marks on Russian text before Chatterbox NFKD preprocessing."""
    if not text or not any("\u0400" <= c <= "\u04ff" for c in text):
        return text
    accentor = _ru_accentor()
    if accentor is None:
        return text
    marked = _WORD.findall(text)
    ignore = [word for word in marked if "\u0301" in word]
    stressed = accentor(text, stress_single_vowel=False, words_to_ignore=ignore or None)
    stressed = format_silero_stress(stressed)
    # The model adds its own guess to words that are already marked, so put those back.
    if ignore and len(_WORD.findall(stressed)) == len(marked):
        words = iter(marked)
        stressed = _WORD.sub(lambda m: w if "\u0301" in (w := next(words)) else m[0], stressed)
    return stressed


def _in_fixed_sizes(vocoder, step: int = 100):
    """Pad spectrograms to multiples of 2 s, and cut the sound to what was asked for.

    ROCm compiles its kernels for each new length, which takes up to 20 s; sound takes 0.3 s.
    """
    import torch

    def run(mel, cache_source=None):
        length = mel.shape[2]
        size = -(-length // step) * step
        silence = -11.5  # log of the smallest magnitude in the spectrogram
        wav, source = vocoder(torch.nn.functional.pad(mel, (0, size - length), value=silence))
        return wav[..., : wav.shape[-1] // size * length], source

    return run


class Voice:
    """Chatterbox. Preparing a reference is slow, so results are kept per reference file."""

    def __init__(self) -> None:
        from chatterbox.models.tokenizers import tokenizer
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        # It would download a word splitter that only Chinese needs.
        tokenizer.ChineseCangjieConverter._init_segmenter = lambda self: None
        # Stress runs in say() before Chatterbox's NFKD pass so ё/й and casing stay intact.
        tokenizer.add_russian_stress = lambda text: text
        self.model = ChatterboxMultilingualTTS.from_pretrained(device=_device())
        self.model.s3gen.hift_inference = _in_fixed_sizes(self.model.s3gen.hift_inference)
        self.prepared: dict[str, object] = {}

    def say(self, text: str, language: str, reference: str, out: Path) -> None:
        import soundfile

        if language == "ru":
            text = stress_russian(text)
        if reference not in self.prepared:
            self.model.prepare_conditionals(reference)
            self.prepared[reference] = self.model.conds
        self.model.conds = self.prepared[reference]
        try:
            audio = self.model.generate(text, language_id=language)
        except IndexError as exc:  # it sometimes stops before the first sound of a short line
            raise ValueError(f"nothing was spoken for {text!r}") from exc
        soundfile.write(str(out), audio.squeeze(0).numpy(), self.model.sr, "PCM_16")


class VoxVoice:
    """VoxCPM2: slower than Chatterbox, with less of the original speaker's accent."""

    steps = 25  # of refinement; 10 is a third faster and sounds rougher

    def __init__(self) -> None:
        from voxcpm import VoxCPM

        path = _snapshot("openbmb/VoxCPM2")
        # Compiling takes minutes for each new length on ROCm.
        self.model = VoxCPM.from_pretrained(path, load_denoiser=False, optimize=False)

    def say(self, text: str, language: str, reference: str, out: Path) -> None:
        import numpy as np
        import soundfile

        audio = self.model.generate(
            text=text, reference_wav_path=reference, cfg_value=2.0, inference_timesteps=self.steps
        )
        audio = np.asarray(audio, dtype="float32").squeeze()
        if not audio.size or not np.abs(audio).max() > 1e-3:
            raise ValueError(f"nothing was spoken for {text!r}")
        soundfile.write(str(out), audio, self.model.tts_model.sample_rate, "PCM_16")


VOICES = {"chatterbox": Voice, "voxcpm2": VoxVoice}


def one_voice(vectors: list[list[float]], seconds: list[float], enough=8.0, alike=0.5) -> list[int]:
    """Pick clips for a voice reference: those most like each other, up to `enough` seconds.

    A group of lines can hold more than one person; the longest lines alone may mix them.
    """

    def cos(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    def support(i):
        return sum(
            s * max(0.0, cos(vectors[i], v) - alike) for v, s in zip(vectors, seconds, strict=True)
        )

    if not vectors:
        return []
    centre = max(range(len(vectors)), key=support)
    picked, total = [], 0.0
    for i in sorted(range(len(vectors)), key=lambda i: -cos(vectors[i], vectors[centre])):
        if picked and (total >= enough or cos(vectors[i], vectors[centre]) < alike):
            break
        picked.append(i)
        total += seconds[i]
    return sorted(picked)
