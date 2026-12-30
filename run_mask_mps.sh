#!/usr/bin/env bash
# One-command stage1 (mask) render tuned for Apple Silicon / 64GB Mac.
#
# Bakes in everything we learned verifying the MPS path on 2026-07-10:
#   - resolves the project Python, denoises on MPS, then exits to free memory
#   - decodes in a fresh MPS process with automatic CPU recovery
#
# Usage:  bash run_mask_mps.sh [STEPS] [CSV]
#   STEPS  denoising steps (default 50; try 2 for a plumbing smoke test)
#   CSV    validation args csv (default: one-row mammoth demo)
#
# Use one CSV row per invocation. Each run saves one latent tensor for decoding.
#
# Run from the repo root. Close other apps first — offload thrashes on unified memory.
set -euo pipefail
cd "$(dirname "$0")"

source magicmotion/scripts/_resolve_python.sh
STEPS="${1:-50}"
CSV="${2:-magicmotion/validation_args/demo/demo_mask_mammoth.csv}"
NAME="$(basename "$CSV" .csv)_${STEPS}steps"
if [[ "${MAGICMOTION_MPS_ATTENTION:-}" == "windowed" ]]; then
  NAME="${NAME}_windowed"
fi
if [[ "${MAGICMOTION_DENOISING_CACHE:-}" == "1" ]]; then
  NAME="${NAME}_cached"
elif [[ "${MAGICMOTION_DENOISING_CACHE:-}" == "adaptive" ]]; then
  NAME="${NAME}_adaptive"
fi
if [[ "${MAGICMOTION_CFG_CUTOFF:-}" == "1" ]]; then
  NAME="${NAME}_cfg_cutoff"
fi
if [[ "${MAGICMOTION_MPS_INT8:-}" == "1" ]]; then
  NAME="${NAME}_int8"
fi
LATENTS="samples/latents_mask_${NAME}.pt"
OUT="samples/demo/stage1/${NAME}_mps.mp4"

"$PY" -c "import einops, torch; assert torch.backends.mps.is_available()" \
  || { echo "!! env sanity check failed (einops / MPS)"; exit 1; }

mkdir -p samples/demo/stage1
echo ">> Denoising on MPS: STEPS=$STEPS  CSV=$CSV  (latents -> $LATENTS)"
MAGICMOTION_DEVICE=mps MAGICMOTION_STEPS="$STEPS" MAGICMOTION_LATENTS_ONLY="$LATENTS" \
  "$PY" magicmotion/inference.py \
    --pretrained_model_name_or_path THUDM/CogVideoX-5b-I2V \
    --pretrained_controlnet_path ckpts/stage1/mask.pt \
    --validation_args_csv "$CSV" \
    --num_validation_videos 1 \
    --height 480 --width 720

echo ">> Decoding saved latents -> $OUT"
MAGICMOTION_DEVICE="${MAGICMOTION_DEVICE:-mps}" "$PY" magicmotion/decode_saved_latents.py "$LATENTS" "$OUT" 8
echo ">> Done: $OUT"
