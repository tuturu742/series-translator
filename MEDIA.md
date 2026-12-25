# Media workers

Install FFmpeg and ffprobe on the worker PATH. The optional cleanup stage needs an FFmpeg build with libx264. Run `PYTHONPATH=src python3 -m unittest -v tests.test_media` to check a local installation. Tests synthesize short video and tones and need no model downloads.

## Direct worker interface

The next section describes the standalone dictionary API in `seriesdub.media_worker`. The normal orchestrator runs inventory and mux through `seriesdub.passes` and uses its own track identifiers (for example `e1` or `x0.0`). Consult its manifest for overrides. Both interfaces use the video processing settings below.

Place the video and sidecars in the series inbox. Use one unique stem per episode, such as `S01E01.mkv`, `S01E01.en.srt`, `S01E01.ru.legacy.mka` and `S01E01.sv.ass`. A sidecar filename must start with the exact stem and a dot. Avoid stems that extend another episode's stem with a dot. Supported extensions are SRT, ASS, SSA, VTT, FLAC, MKA, AAC, AC3, EAC3, DTS, MP3, M4A, WAV, OGG and Opus. Language tags take precedence over filename segments. Use en/eng, ru/rus or sv/swe. The first untagged audio stream gets the configured source language if it is the first embedded audio track.

Inventory writes `manifest.json` in the episode directory. Track IDs are zero-based strings in source stream order followed by lexically sorted sidecars. The separate `index` field identifies the input stream within that file. Check IDs again after adding or removing sidecars. The worker receives arrays `drop_track`, `resync_only` and `use_base` containing track IDs. The muxer follows sync replacements, preserves source chapters and attachments, and copies codecs by default. MP4 mov_text subtitles become SubRip. Other unsupported Matroska codecs can cause a job error. The previous output survives a failed render.

For translation and dubbing passes the muxer also picks up `work/generated/<lang>.srt` and `work/generated/<lang>.wav` for current targets. Legacy dubs remain unless `audio_policy.overwrite_existing_dub` is true and a generated audio track exists for that language. The output is `out/<episode>.mkv`.

The optional `[mux]` section accepts `dub_codec` (aac, libopus, eac3, flac) and `dub_bitrate` (for example 192k) for generated audio. Use `default_audio_lang` and `default_subtitle_lang` to select the first matching stream of each type. If the requested language is missing, the first available audio plays and no subtitle is marked default.

## Optional video processing

```toml
[passes]
video_cleanup = true

[video_clean]
enabled = true
denoise = true
deblock = false
target_height = 0
# crop = [0, 140, 1920, 800]
preserve_color_metadata = true
keep_original_video_track = false
remove_logo = false
max_mask_area_pct = 3.5
```

With the pass off, mux copies the original video. With it on, the first non-cover video stream goes through the selected filters in order. A fixed logo rectangle uses FFmpeg delogo, followed by optional crop (x, y, width, height in source pixels), weak deblocking, HQDN3D noise reduction and Lanczos scaling. Set the target height to a positive even number to scale proportionally. Filtered video is encoded as H.264 CRF 17. Color preservation forwards matrix, range, primaries and transfer tags. Dynamic HDR metadata may be lost. Enable the original track for comparison.

To remove a static logo, set `remove_logo = true` and create `kb/video_masks/logo_box.json` under the series directory.

```json
{"resolution":[1920,1080],"x":1760,"y":32,"w":120,"h":60}
```

The box must lie strictly inside the frame. Missing masks, resolution mismatches and invalid or oversized regions skip logo removal and add a warning. A misaligned logo within a matching resolution requires visual review. This worker does not infer moving masks, perform temporal inpainting or extract hardcoded subtitle text.
