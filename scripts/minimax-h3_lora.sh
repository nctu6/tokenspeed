#!/usr/bin/env bash
#
# minimax-h3_lora.sh -- MiniMax-H3 with a DiT LoRA fused at load
# (default: the Camera Motion LoRA, Jojocodex, r=16, text-to-video DiT and
# token-refiner attention + MLP)
# =============================================================================
#
# The adapter is fused into the DiT of the server's task at load: --lora
# transformer=PATH for TASK_TYPE=t2va (which also serves fl2va), --lora
# transformer_ref=PATH for TASK_TYPE=ref2va. For the Camera Motion LoRA,
# start each prompt with the trigger phrase "camera motion", then subject,
# scene and the camera move, as the model card's prompt library does:
#   camera motion, two men in martial arts stances in an abandoned warehouse,
#   slow push-in with slight orbit around the fighters, cinematic lighting
# All other knobs are those of scripts/minimax-h3.sh.
#
#   LORA_PATH   default: .../camera_motion_h3_lora_v1_3000_pruned.safetensors;
#               camera_motion_h3_lora_v1_1000_pruned.safetensors is the
#               1000-step checkpoint. A Ref2VA adapter needs TASK_TYPE=ref2va.
#   LORA_SCALE  default: 1.0 (the Camera Motion card: 0.8 gentler moves, 1.0
#               distinct ones, above 1.2 the frame may turn unstable)
#   TASK_TYPE   default: t2va (t2va | fl2va | ref2va)
#
# Usage:
#   ./scripts/minimax-h3_lora.sh
#   LORA_SCALE=0.8 ./scripts/minimax-h3_lora.sh
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
LORA_PATH="${LORA_PATH:-/models/LORA/Jojocodex/minimax-h3-Camera-Motion-lora/camera_motion_h3_lora_v1_3000_pruned.safetensors}"
LORA_SCALE="${LORA_SCALE:-1.0}"
export TASK_TYPE="${TASK_TYPE:-t2va}"
export MODEL_VARIANT="${MODEL_VARIANT:-$TASK_TYPE}"
case "$TASK_TYPE" in
    t2va | fl2va) COMPONENT=transformer ;;
    ref2va) COMPONENT=transformer_ref ;;
    *)
        echo "ERROR: TASK_TYPE='$TASK_TYPE' must be t2va, fl2va or ref2va (one DiT partition)." >&2
        exit 1
        ;;
esac
exec "$SCRIPT_DIR/minimax-h3.sh" --lora "$COMPONENT=$LORA_PATH" --lora-scale "$LORA_SCALE" "$@"
