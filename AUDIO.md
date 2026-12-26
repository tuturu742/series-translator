# Audio passes

Enable `resync_existing`, `asr_and_diarize`, and `dub_tts` independently in
`[passes]`. Translation consumes `work/transcript.json` and creates the speech
scripts that TTS reads from `work/<lang>.json`. A standalone TTS pass can reuse
those scripts. The audio settings below are worker options.

```toml
[audio]
demucs = true
demucs_command = ["demucs"]
whisperx = ["whisperx", "--model", "large-v3"]
embedding_command = ["speechbrain"]
tts_command = ["chatterbox"]
preview_espeak = false

[audio_policy]
overwrite_existing_dub = false
max_tts_tempo_stretch = 1.15
duck_accompaniment = true
```

## Built-in models

`["builtin"]` as the value of `demucs_command`, `whisperx`, `embedding_command`
or `tts_command` selects the models in `seriesdub.speech`: Demucs htdemucs,
Whisper large-v3 (KB-Whisper for Swedish), ECAPA speaker embeddings and
multilingual Chatterbox. None of them needs an account.

```sh
scripts/fetch-models.sh /path/to/models
podman build -f workers/speech_worker/Containerfile -t localhost/seriesdub-speech-worker .
```

Workers run without network access. Mount the models as `/models` (read-only)
and a writable folder as `/cache`, which keeps compiled GPU kernels:

```toml
[workers.asr_diarize_worker]      # the same for tts_worker; sub_sync_worker needs no devices
kind = "container"
image = "localhost/seriesdub-speech-worker:latest"
devices = ["/dev/kfd", "/dev/dri"]
mounts = ["/path/to/models:/models:ro", "/path/to/models/cache:/cache"]
```

If the episode has text subtitles in the spoken language that follow the speech
word for word, they correct misheard words, names and punctuation in the
transcript. Shortened subtitles change nothing. Voices whose average embeddings
are at least 0.6 alike count as one speaker.

## Commands

Only accept model commands from trusted configuration. They are executable
argument lists, run directly without a shell. Provision dependencies and model
weights in the relevant worker environments. Set up WhisperX diarization
access in the worker environment. Never commit model tokens. Only use
references you have permission to synthesize.

## Stages and artifacts

* Sync compares each existing dub and text subtitle with the original audio.
  Subtitles are compared with speech found by a voice detector (Silero VAD, on
  the CPU), dubs by loudness. A constant offset or linear drift is corrected.
  Subtitles made for another cut, whose offset jumps at the breaks, are
  realigned piece by piece (up to 60 seconds either way, pieces of at least a
  minute). Dubs made for another cut are left alone. Offsets under 80 ms are
  ignored. A constant dub offset is applied while packaging, without encoding
  again. The report has `offset_ms`, `drift_ppm`, `pieces` and `confidence`;
  ambiguous matches are left as they are, with a warning. Bitmap subtitles are
  not aligned.
* ASR uses the original speech track. Demucs produces the vocals and
  accompaniment with htdemucs. With `demucs = false` ASR uses the full mix
  and generated speech has no background. WhisperX runs with `--diarize`
  and writes aligned segments. Additional audio marked `used-as-base` goes
  through separate transcription for terminology comparisons in
  `work/base_dubs.json`.
* The diarize pass matches WhisperX speakers to the series voice bank.
  The special value `["speechbrain"]` requires the optional SpeechBrain
  package with the ECAPA VoxCeleb model. A custom command receives one
  mono 16 kHz WAV path and must print a JSON array of floats. Without an
  embedding command, labels stay local to the episode. The longest segment
  per speaker (1 to 12 seconds) supplies the reference. Cosine scores go to
  `work/similarity.json`. Set `speaker_match_threshold` (default 0.6) or
  `auto_enroll_new_speakers` (default true) in `kb/voices/manifest.json`.
  New entries store a JSON centroid and one locked WAV. Keep the same
  embedding model across episodes. No automatic voice quality ranking yet.
* TTS skips existing target audio unless overwrite is enabled. The special
  value `["chatterbox"]` requires multilingual Chatterbox, torch and torchaudio
  in the TTS worker. A custom command receives three arguments in order,
  language code, reference WAV path and output WAV path. Read UTF-8 text
  from standard input and write a PCM WAV. For a local timing preview
  without speaker references, use `tts_command = []` and
  `preview_espeak = true` with espeak-ng installed. This preview uses generic
  voices. A line that does not fit its time first loses its long pauses, then
  FFmpeg raises the tempo up to the cap. The built-in model speaks a line up
  to three times when it rambles on after the text. FFmpeg also ducks the accompaniment using
  sidechain compression. Missing references fall back to the first available
  character by ID, then to espeak-ng if the bank has no usable references.
  Speech that exceeds the tempo cap continues past its scheduled end.
  Overlaps are mixed at their original timestamps. Warnings mark
  fallback voices, skipped lines and missing accompaniment, and count the
  lines over the tempo cap and overlaps beyond 100 ms. A language with no usable speech is flagged and skipped.
  The stage fails when no requested new dub can be synthesized.
  Each successful language produces
  `work/generated/<lang>.wav`.
  Names the recogniser misspells can be corrected for a whole series with
  `spelling = { "Smyth" = "Smith" }` under `[audio]` in `series.toml`.
  Lines marked `undubbed` in the transcript, songs and cries without words,
  are not translated or dubbed. The built-in models set the mark. The original
  voices are mixed back in there and wherever else nothing is dubbed.
  Spoken lines are kept in `work/speech_lines/<lang>/`, so an interrupted
  episode goes on where it stopped and only changed lines are spoken again.
  Expect about 7 seconds per line on Strix Halo with the built-in model.

Run `python -m unittest tests.test_audio` from the installed project. The
tests use synthetic signals and deterministic stand-ins for model commands.
They need no model downloads or GPU. Test native inference separately with
your local weights and runtime.
