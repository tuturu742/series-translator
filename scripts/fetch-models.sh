#!/usr/bin/env bash
# Download the speech models (about 21 GB) into DIR, which workers mount as /models.
# None of them needs an account. Running it again only fetches what is missing.
set -euo pipefail
dir=${1:?usage: fetch-models.sh DIR}
export HF_HOME="$dir/hf" HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$dir/torch/hub/checkpoints" "$dir/cache"

whisper=(--include '*.json' --include '*.txt' --include 'model.safetensors')
hf download openai/whisper-large-v3 "${whisper[@]}"
hf download KBLab/kb-whisper-large "${whisper[@]}"
hf download speechbrain/spkrec-ecapa-voxceleb
hf download MIT/ast-finetuned-audioset-10-10-0.4593 --include '*.json' --include '*.safetensors'
hf download ResembleAI/chatterbox --include ve.pt --include 't3_mtl23ls_v2.safetensors' \
    --include s3gen.pt --include grapheme_mtl_merged_expanded_v1.json --include conds.pt \
    --include Cangjie5_TC.json
hf download openbmb/VoxCPM2

demucs="$dir/torch/hub/checkpoints/955717e8-8726e21a.th"
[ -s "$demucs" ] || curl -fL --retry 3 -o "$demucs.part" \
    https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th
[ -s "$demucs" ] || mv "$demucs.part" "$demucs"
