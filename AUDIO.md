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

Only accept model commands from trusted configuration. They are executable
argument lists, run directly without a shell. Provision dependencies and model
weights in the relevant worker environments. Set up WhisperX diarization
access in the worker environment. Never commit model tokens. Only use
references you have permission to synthesize.

## Stages and artifacts

* Sync needs FFmpeg only. It measures activity every 50 ms against the original
  audio and finds peaks within ±30 seconds across up to nine windows. It fits
  a robust linear offset and drift, then adjusts text subtitle timestamps or
  produces a corrected FLAC. Positive offset delays a track. The manifest
  retains the original path and records `replacement`, `offset_ms`, `drift_ppm`
  and a correlation score under `sync`. The heuristic can mistake loud effects
  for dialogue. Ambiguous or nonlinear matches are left intact with warnings.
  No cut-by-cut repair or bitmap subtitle alignment yet.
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
  `work/similarity.json`. Set `speaker_match_threshold` (default 0.72) or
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
  voices. FFmpeg fits the speech tempo and ducks the accompaniment using
  sidechain compression. Missing references fall back to the first available
  character by ID, then to espeak-ng if the bank has no usable references.
  Speech that exceeds the tempo cap continues past its scheduled end.
  Overlaps are mixed at their original timestamps. Warnings mark overlaps
  beyond 100 ms, fallback voices, capped tempo, skipped lines and missing
  accompaniment. A language with no usable speech is flagged and skipped.
  The stage fails when no requested new dub can be synthesized.
  Each successful language produces
  `work/generated/<lang>.wav`.

Run `python -m unittest tests.test_audio` from the installed project. The
tests use synthetic signals and deterministic stand-ins for model commands.
They need no model downloads or GPU. Test native inference separately with
your local weights and runtime.
