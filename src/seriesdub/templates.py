"""Starting configuration files."""

SERIES = """\
# Every key is optional; the values shown are the defaults.
# To change something for one episode, put a file with the same sections beside it in inbox/,
# named like the episode: S01E05.toml

[series]
title = ""
source_lang = "en"
target_langs = ["ru", "sv"]

[passes]
resync_existing = true
video_cleanup = false
asr_and_diarize = true
wiki_enrichment = true
translate_subs = true
dub_tts = true
mux_mkv = true

[wiki]
languages = ["en", "ru", "sv"]
seed_glossary = true
spoiler_guard = "warn_only"          # "off" | "warn_only" | "strict_season"
prefer_episode_canon_on_conflict = true

[video_clean]                        # used when passes.video_cleanup = true
mode = "restore_only"                # "restore_only" | "clean_and_scale" | "full_unattended"
target_height = 0                    # 0 = keep source height
preserve_color_metadata = true
allow_temporal_inpaint = false
max_mask_area_pct = 3.5
require_series_mask_for_logos = true
keep_original_video_track = false

[audio_policy]
overwrite_existing_dub = false
max_tts_tempo_stretch = 1.15
duck_accompaniment = true

[subtitle_policy]
overwrite_existing = false           # true: translate even where the file has subtitles

[mux]
dub_codec = "aac"                    # "aac" | "libopus" | "eac3" | "flac"
dub_bitrate = "192k"
# default_audio_lang = "ru"          # default: the original track
# default_subtitle_lang = "ru"       # default: subtitles off
"""

GLOBAL = """\
[hardware]
gpu_lease_timeout_s = 21600

[orchestrator]
max_retries = 2
retry_delay_s = 5
scan_interval_s = 15
inbox_settle_s = 20                  # leave files alone until unchanged for this long

[tui]
refresh_s = 1.0

# Defaults for every series, in the form of series.toml:
# [defaults.mux]
# dub_codec = "libopus"
"""

RUNTIMES = """\
# One table per worker; the command line of `seriesdub.entrypoint` is appended.
#
# [llm_server]                       # started for the translation pass, stopped after it
# model = "/models/translator.gguf"  # without this section, [llm] endpoint is used
#
# [workers.tts_worker]
# kind = "container"                 # or "command" for a local virtual environment
# image = "localhost/seriesdub-tts-worker:latest"
# devices = ["/dev/kfd", "/dev/dri"]
# mounts = ["~/.cache/huggingface:/root/.cache/huggingface"]
# network = "none"
# timeout_s = 21600
"""
