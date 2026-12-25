# SeriesDub Manager — Technical Architecture & Agent Specification

**Target Hardware:** AMD Ryzen AI Max+ 395 (Strix Halo, Radeon 8060S / `gfx1151`, 128 GB unified memory)  
**Target OS & Runtime:** Linux, containerized workers (Podman/Docker) with ROCm/HIP & Vulkan support  
**Languages in Scope:** English (`en`), Russian (`ru`), Swedish (`sv`) — bidirectional/multi-target series support  
**Primary UX:** Terminal User Interface (TUI) for unattended batch orchestration & monitoring; CLI reserved strictly for debugging/manual overrides  
**Output Packaging:** Single multi-track `.mkv` per episode containing video (copied or cleaned/scaled), original audio, existing/resynced/new dub tracks, and all subtitle tracks  

---

## 1. Design Goals & Constraints

1. **Composable, Optional Passes:** Not every episode needs every pass. Series and per-file profiles enable/disable video cleanup, watermark/OSD removal, rescaling, legacy-track resync, wiki enrichment, translation, voice-locked TTS, and muxing independently.
2. **Near-Zero-Touch / Unattended Execution:** Dropping new files into a series inbox runs only the configured passes without mandatory review pauses.
3. **Cross-Episode & Cross-Language Continuity:** Maintain a versioned **Series Knowledge Base (KB)** combining episode-derived facts, locked voice banks, and optional **multi-language wiki snapshots**.
4. **Existing-Asset Reuse & Resync:** Support source containers with existing dubs or subtitles—even desynced—to repair them in place or use them as a base for translation/KB seeding.
5. **Bandwidth-Aware Local AI:** Strix Halo's 128 GB unified memory removes VRAM-capacity bottlenecks, while memory bandwidth favors sequential GPU-lease execution, isolated worker runtimes, and MoE/quantized models where appropriate.

---

## 2. User Interface (TUI-First, CLI for Debugging)

* **TUI (`seriesdub`):**
  * **Series & Queue Pane:** Active series, pending/running/completed episodes, active pass chain, ETA, and progress bars.
  * **Asset & Sync Inspector:** Embedded/sidecar tracks, measured offset/drift (ms & ppm), sync confidence, and dispositions (`resynced`, `used-as-base`, `kept-as-is`, `replaced`).
  * **Video Pass Status:** Per-episode state (`copy`, `scaled`, `cleaned`, `flagged:mask_drift`) and quick jump to flagged timestamps.
  * **Live Telemetry Pane:** Unified memory (GTT/VRAM) usage, active worker container, thermal/power state, and current stage.
  * **Continuity & Wiki Inspector:** Glossary terms, interwiki alignments, speaker-to-character mappings, and spoiler/conflict flags.
  * **Exceptions Queue:** Surfaces only hard failures, severe sync/lip-sync anomalies, low-confidence video masks, or strict-mode conflicts.
* **Debug CLI (`seriesdub-dbg`):**
  * Run or re-run individual passes (`inventory`, `sync`, `video_clean`, `asr`, `diarize`, `wiki_index`, `translate`, `tts`, `mux`).
  * Export A/B video contact sheets (`raw` vs. `mask` vs. `cleaned`), VAD sync curves, or speaker similarity matrices.
  * Force track dispositions (`--use-base`, `--resync-only`, `--drop-track`) or rebuild wiki/KB indexes.

---

## 3. Repository & Series Knowledge Base Layout

```text
/srv/seriesdub/
├── config/
│   ├── global.toml                  # Hardware limits, TUI settings, pass defaults
│   └── runtimes.toml                # Container images & ROCm/Vulkan flags per worker
├── workers/                         # Isolated per-stage services/containers
│   ├── media_worker/                # ffprobe/ffmpeg, stream inventory, VAD/audio sync, Demucs
│   ├── sub_sync_worker/             # Subtitle offset/drift/VAD/anchor alignment
│   ├── video_clean_worker/          # Optional crop/scale, denoise/deblock, mask & temporal inpaint
│   ├── asr_diarize_worker/          # WhisperX + word alignment + diarization
│   ├── wiki_worker/                 # Ingest, chunk, interwiki-link & retrieve per-lang wiki dumps
│   ├── llm_worker/                  # llama.cpp / ROCm-Vulkan server for translation & KB updates
│   ├── tts_worker/                  # Multi-lingual voice-cloning TTS (en / ru / sv)
│   └── mux_worker/                  # Audio mixing & single multi-track MKV packaging
└── series/
    └── <series_slug>/
        ├── series.toml                # Enabled passes, languages, sync/base, video & wiki policies
        ├── inbox/                   # Drop episode .mkv/.mp4 + optional sidecar subs/dubs/passes
        ├── kb/
        │   ├── glossary.json          # Locked terms, names, honorifics, per-lang translations & provenance
        │   ├── lore_summary.md        # Rolling cross-episode synopsis & relationships
        │   ├── entities.sqlite        # Aliases, first-seen episode, confidence, wiki links
        │   ├── pending_terms.json     # Unresolved/conflicting proposals (non-blocking)
        │   ├── voices/
        │   │   ├── manifest.json      # character_id -> reference clips & embedding centroids
        │   │   └── <CHAR_ID>/
        │   │       ├── ref_01.wav
        │   │       └── embedding.npy
        │   ├── video_masks/           # Per-series ROI/mask presets (static_bug.png, crop_box.json)
        │   └── wiki/                  # Per-language wiki sources & normalized indexes
        │       ├── sources/           # Raw dumps/HTML/MD/ZIM snapshots (en, ru, sv)
        │       ├── index.sqlite       # FTS/embedding chunks tagged by lang, entity, season_hint
        │       └── interwiki_map.json # Cross-language page/entity links
        ├── episodes/
        │   └── S01E01/
        │       ├── state.json         # Pass statuses, hashes, sync reports, retries
        │       ├── manifest.json      # Discovered tracks, pass plan & dispositions
        │       ├── work/              # Stems, sync'd tracks, cleaned video, alignment, raw TTS
        │       └── out/
        │           └── S01E01.mkv     # Single final multi-track MKV
        └── logs/
```

---

## 4. Per-Series Knowledge Base: Glossaries, Voices & Multi-Language Wikis

### 4.1 Multi-Language Wiki Ingestion (`wiki_worker`)
* **Supported Inputs:** MediaWiki/Fandom XML dumps, saved HTML/Markdown exports, ZIM archives, or curated lore notes per language (`en`, `ru`, `sv`).
* **Alignment & Grounding:**
  * Match pages across languages using interwiki links, infobox IDs, or embedding similarity to build `interwiki_map.json`.
  * Extract candidate proper nouns, ranks, locations, and terminology into `glossary.json` with `provenance: "wiki:<lang>"` and `locked: false` (unless explicitly promoted by policy).
  * During translation, retrieve **only** top-matching entity/lore snippets for lines appearing in the current episode—never stuff an entire wiki into the prompt.
* **Spoiler & Conflict Guardrails:**
  * Tag chunks with optional `max_season` / `spoiler_tier` metadata when available.
  * When wiki phrasing contradicts an existing locked glossary entry or confirmed episode transcript, record a conflict in `pending_terms.json` rather than silently overwriting established series canon.

### 4.2 `kb/glossary.json` (Example)
```json
{
  "series_slug": "example-show",
  "source_lang": "en",
  "target_langs": ["ru", "sv"],
  "terms": [
    {
      "term_id": "TERM_001",
      "source_term": "Commander Vance",
      "category": "title_character",
      "locked": true,
      "translations": {
        "ru": "Командир Вэнс",
        "sv": "Kommendör Vance"
      },
      "provenance": ["wiki:en", "wiki:ru", "episode:S01E01"],
      "notes": "Keep surname untranslated"
    }
  ]
}
```

### 4.3 `kb/voices/manifest.json` (Example)
```json
{
  "characters": {
    "CHAR_001": {
      "name": "Vance",
      "centroid_model": "wespeaker-or-ecapa",
      "reference_clips": [
        { "episode": "S01E01", "path": "CHAR_001/ref_01.wav", "snr_db": 28.4, "duration_s": 9.2 }
      ],
      "locked_after_episode": "S01E02"
    }
  },
  "speaker_match_threshold": 0.72,
  "auto_enroll_new_speakers": true
}
```

---

## 5. Existing Track Ingestion, Resync & Base-Asset Rules

1. **Inventory (`manifest.json`):** Probe embedded and sidecar audio/subtitle tracks alongside the pass plan.
2. **Audio Dub Resync:** Estimate constant offset, then linear drift (`ppm`), falling back to piecewise/segment alignment only for cadence mismatches or cut edits. Flag low-confidence warps in TUI exceptions.
3. **Subtitle Resync:** Align `.srt`/`.ass` tracks against speech anchors/ASR timelines; preserve formatting when only shifting.
4. **Base-Asset Reuse:**
   * *Subtitles as base:* Seed glossary terms and compare phrasing alongside ASR.
   * *Dubs as base:* Run ASR on resynced dubs for terminology reconciliation; keep high-confidence legacy dubs as secondary/legacy tracks unless `overwrite_existing_dub = true`.
   * *Voice reference priority:* Prefer clean original speaker stems; fall back to existing dubs only when original vocals are unusable.

---

## 6. Composable Passes & `series.toml` Configuration

```toml
[passes]
resync_existing = true
video_cleanup = false
asr_and_diarize = true
wiki_enrichment = true
translate_subs = true
dub_tts = true
mux_mkv = true

[wiki]
enabled = true
languages = ["en", "ru", "sv"]
seed_glossary = true
spoiler_guard = "warn_only"          # "off" | "warn_only" | "strict_season"
prefer_episode_canon_on_conflict = true

[video_clean]
enabled = false                      # Opt-in per series/file
mode = "restore_only"                # "restore_only" | "clean_and_scale" | "full_unattended"
target_height = 0                    # 0 = keep source height, or e.g. 1080 / 2160
preserve_color_metadata = true
allow_temporal_inpaint = false       # Watermark / OSD / player-element removal
max_mask_area_pct = 3.5              # Flag if detected mask exceeds threshold
require_series_mask_for_logos = true # Prefer KB masks over blind detection
keep_original_video_track = false    # Optional A/B comparison track in MKV

[audio_policy]
overwrite_existing_dub = false
max_tts_tempo_stretch = 1.15
duck_accompaniment = true
```

---

## 7. End-to-End Execution Flow & Strix Halo 128 GB Rules

1. **Ingest & Pass Plan:** Fingerprint inbox files + optional sidecars; resolve active passes from `series.toml` (and any per-file override).
2. **Sync & Repair:** Resync existing dubs/subs before stem/ASR alignment.
3. **Video Cleanup (Optional):** Run before `mux_worker` (after extracting any hardcoded-sub OCR/sync anchors). Preserve HDR/SDR color tags; route low-confidence masks to the TUI exceptions queue.
4. **Demux, ASR & Speaker Locking:** Separate vocals/accompaniment, transcribe/diarize, and match speakers against `kb/voices/manifest.json`.
5. **Wiki-Grounded Two-Pass Translation:** Combine `glossary.json`, compact `lore_summary.md`, retrieved `kb/wiki/` snippets, and any resynced base tracks to generate target subtitles and timing-aware dub scripts; append KB deltas/conflicts.
6. **Voice-Locked TTS & Single-File Mux:** Synthesize missing/requested dubs with locked character voices, mix with accompaniment, and emit **one** `out/<episode>.mkv` containing video, original audio, resynced/new dub tracks, and all subtitle tracks.
7. **Single-GPU-Stage Lease & Isolation:** Orchestrator grants one heavy compute lease at a time across `video_clean_worker`, `asr_diarize_worker`, `llm_worker`, and `tts_worker` in separate containers/venvs, checkpointing every stage in `state.json`.

---

## 8. Suggested Implementation Milestones for Coding Agents

1. **Milestone 1 — Orchestrator Core & Config:** Implement `series.toml` / `global.toml` loaders, SQLite job state, `state.json` checkpointing, and the single-GPU-stage lease manager.
2. **Milestone 2 — Track Inventory & Mux Worker:** Build `ffprobe`/`ffmpeg` stream inventory (`manifest.json`), single multi-track `.mkv` packaging, and `seriesdub-dbg` CLI stubs.
3. **Milestone 3 — TUI Shell (`seriesdub`):** Build the Textual (or equivalent) TUI showing queue, active pass chain, telemetry, and exceptions.
4. **Milestone 4 — Sync & Audio Pipeline:** Add `sub_sync_worker`, Demucs stem split, WhisperX ASR/diarization, and cross-episode speaker matching against `kb/voices/manifest.json`.
5. **Milestone 5 — Wiki KB & LLM Translation:** Implement `wiki_worker` (chunking + interwiki alignment + spoiler/conflict guardrails) and two-pass `llm_worker` translation.
6. **Milestone 6 — TTS & Optional Video Clean:** Add multi-lingual voice-cloning `tts_worker` (`en`/`ru`/`sv`) with tempo fitting, followed by opt-in `video_clean_worker`.