#!/usr/bin/env bash
# Export a verl FSDP/FSDP2 actor checkpoint to a Hugging Face model directory.
set -euo pipefail

: "${ACTOR_CHECKPOINT_DIR:?Set ACTOR_CHECKPOINT_DIR to .../global_steps_N/actor}"
: "${OUTPUT_MODEL_DIR:?Set OUTPUT_MODEL_DIR to the destination HF model directory}"

if [[ ! -d "${ACTOR_CHECKPOINT_DIR}" ]]; then
  echo "Actor checkpoint directory does not exist: ${ACTOR_CHECKPOINT_DIR}" >&2
  exit 2
fi
if [[ -e "${OUTPUT_MODEL_DIR}" && ! -d "${OUTPUT_MODEL_DIR}" ]]; then
  echo "Output model path exists and is not a directory: ${OUTPUT_MODEL_DIR}" >&2
  exit 2
fi
if [[ -d "${OUTPUT_MODEL_DIR}" && -n "$(find "${OUTPUT_MODEL_DIR}" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; then
  echo "Refusing to merge into a non-empty output directory: ${OUTPUT_MODEL_DIR}" >&2
  exit 2
fi

mkdir -p "${OUTPUT_MODEL_DIR}"
python -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "${ACTOR_CHECKPOINT_DIR}" \
  --target_dir "${OUTPUT_MODEL_DIR}"
