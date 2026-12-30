#!/usr/bin/env bash
# One-command stage1 (mask) render tuned for Apple Silicon / 64GB Mac.
#
# Bakes in everything we learned verifying the MPS path on 2026-07-10:
#   - resolves the project Python, denoises on MPS, then exits to free memory
#   - decodes in a fresh MPS process with automatic CPU recovery
#
# Usage:  bash run_mask_mps.sh [STEPS|PRESET] [CSV]
#   STEPS   denoising steps (default 50; try 2 for a plumbing smoke test)
#   PRESET  preview, balanced or quality
#   CSV    validation args csv (default: one-row mammoth demo)
#
# Use one CSV row per invocation. Each run saves one latent tensor for decoding.
#
# Run from the repo root. Close other apps first — offload thrashes on unified memory.
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-}" in
  -h|--help)
    echo "Usage: bash run_mask_mps.sh [STEPS|preview|balanced|quality] [CSV]"
    exit 0
    ;;
  --preset)
    if [[ -z "${2:-}" || "$2" =~ ^[0-9]+$ ]]; then
      echo "Expected preview, balanced or quality" >&2
      exit 2
    fi
    shift
    ;;
esac

source magicmotion/scripts/_resolve_python.sh
CSV="${2:-magicmotion/validation_args/demo/demo_mask_mammoth.csv}"
if [[ -n "${1:-}" ]]; then
  if [[ "$1" =~ ^[0-9]+$ ]]; then
    unset MAGICMOTION_PRESET
    export MAGICMOTION_STEPS="$1"
  else
    export MAGICMOTION_PRESET="$1"
  fi
fi

# Resolve the same options as inference before naming either output.
SETTINGS=$("$PY" -c '
import sys, torch
sys.path.insert(0, "magicmotion")
from render_presets import preset_name, render_settings
if not torch.backends.mps.is_available():
    sys.exit("MPS is unavailable")
try:
    name = preset_name(None)
    settings = render_settings(name, torch.device("mps"))
except ValueError as error:
    sys.exit(str(error))
print(settings.steps, settings.suffix(name))
')
read -r STEPS SUFFIX <<< "$SETTINGS"
NAME="$(basename "$CSV" .csv)_${STEPS}steps${SUFFIX}"
LATENTS="samples/latents_mask_${NAME}.pt"
OUT="samples/demo/stage1/${NAME}_mps.mp4"

mkdir -p samples/demo/stage1
echo ">> Denoising on MPS: STEPS=$STEPS  CSV=$CSV  (latents -> $LATENTS)"
MAGICMOTION_DEVICE=mps MAGICMOTION_LATENTS_ONLY="$LATENTS" \
  "$PY" magicmotion/inference.py \
    --pretrained_model_name_or_path THUDM/CogVideoX-5b-I2V \
    --pretrained_controlnet_path ckpts/stage1/mask.pt \
    --validation_args_csv "$CSV" \
    --num_validation_videos 1 \
    --height 480 --width 720

echo ">> Decoding saved latents -> $OUT"
MAGICMOTION_DEVICE="${MAGICMOTION_DEVICE:-mps}" "$PY" magicmotion/decode_saved_latents.py "$LATENTS" "$OUT" 8
echo ">> Done: $OUT"
