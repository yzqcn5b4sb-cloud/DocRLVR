#!/usr/bin/env bash
# Launch DocRLVR with the official verl trainer. This repository does not
# reimplement GRPO, rollout, distributed optimization, or checkpoint handling.
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the instruct-tuned VLM checkpoint or HF model ID}"
: "${TRAIN_PARQUET:?Set TRAIN_PARQUET to the generated task-specific Parquet file}"
: "${TASK:?Set TASK to gpr or vpl}"

if [[ "${TASK}" != "gpr" && "${TASK}" != "vpl" ]]; then
  echo "TASK must be gpr or vpl" >&2
  exit 2
fi
if [[ ! -f "${TRAIN_PARQUET}" ]]; then
  echo "TRAIN_PARQUET does not exist: ${TRAIN_PARQUET}" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# verl requires a non-empty val_files list in the supported PPO trainer path.
# Validation is disabled below. If a true held-out set is available, pass it via
# VAL_PARQUET; never enable validation while VAL_PARQUET points at TRAIN_PARQUET.
VAL_PARQUET="${VAL_PARQUET:-${TRAIN_PARQUET}}"
if [[ ! -f "${VAL_PARQUET}" ]]; then
  echo "VAL_PARQUET does not exist: ${VAL_PARQUET}" >&2
  exit 2
fi
if [[ "${VAL_PARQUET}" == "${TRAIN_PARQUET}" ]]; then
  echo "NOTE: using TRAIN_PARQUET as a loader-only val_files placeholder; validation is disabled."
fi

OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/checkpoints/docrlvr_${TASK}}"
SAVE_FREQ="${SAVE_FREQ:-10}"
WARMUP_STEPS="${WARMUP_STEPS:-200}"
if ! [[ "${SAVE_FREQ}" =~ ^[1-9][0-9]*$ ]]; then
  echo "SAVE_FREQ must be a positive integer so a final checkpoint is written." >&2
  exit 2
fi

python - <<'PY'
import torch
try:
    import verl
except Exception as exc:
    raise SystemExit(f"Failed to import verl in the active environment: {exc}") from exc
if torch.cuda.device_count() < 8:
    raise SystemExit(f"DocRLVR paper config requires 8 visible GPUs; found {torch.cuda.device_count()}")
print(f"verl import: OK; visible CUDA GPUs: {torch.cuda.device_count()}")
for index in range(8):
    print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
PY

PLAN_ARGS=(
  --parquet "${TRAIN_PARQUET}"
  --batch-size 32
  --epochs 1
  --warmup-steps "${WARMUP_STEPS}"
)
if [[ "${ALLOW_SHORT_WARMUP:-0}" == "1" ]]; then
  PLAN_ARGS+=(--allow-short-warmup)
fi
python "${REPO_ROOT}/scripts/check_training_plan.py" "${PLAN_ARGS[@]}"

if [[ -e "${OUTPUT_DIR}" && ! -d "${OUTPUT_DIR}" ]]; then
  echo "OUTPUT_DIR exists and is not a directory: ${OUTPUT_DIR}" >&2
  exit 2
fi
if [[ -d "${OUTPUT_DIR}" && -n "$(find "${OUTPUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "OUTPUT_DIR is not empty; choose a fresh OUTPUT_DIR to avoid mixing runs: ${OUTPUT_DIR}" >&2
  exit 2
fi
mkdir -p "${OUTPUT_DIR}"

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=true \
  algorithm.use_kl_in_reward=false \
  data.train_files="['${TRAIN_PARQUET}']" \
  data.val_files="['${VAL_PARQUET}']" \
  data.prompt_key=prompt \
  data.image_key=images \
  data.train_batch_size=32 \
  data.val_batch_size=1 \
  data.max_prompt_length=32768 \
  data.max_response_length=4096 \
  data.filter_overlong_prompts=false \
  data.truncation=error \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.trust_remote_code=true \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.model.use_remove_padding=true \
  actor_rollout_ref.model.use_fused_kernels=true \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.actor.fsdp_config.param_offload=false \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
  actor_rollout_ref.actor.use_dynamic_bsz=true \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=49152 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.checkpoint.save_contents='["model","optimizer","extra"]' \
  actor_rollout_ref.actor.checkpoint.load_contents='["model","optimizer","extra"]' \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef=0.005 \
  actor_rollout_ref.actor.kl_loss_type=kl \
  actor_rollout_ref.actor.optim.optimizer=AdamW \
  actor_rollout_ref.actor.optim.optimizer_impl=torch.optim \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.lr_warmup_steps="${WARMUP_STEPS}" \
  actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
  actor_rollout_ref.actor.optim.weight_decay=0.01 \
  actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.ref.fsdp_config.param_offload=true \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=49152 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.enable_chunked_prefill=true \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=49152 \
  actor_rollout_ref.rollout.enforce_eager=false \
  actor_rollout_ref.rollout.free_cache_engine=true \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.rollout.do_sample=true \
  reward.reward_manager.name=naive \
  reward.custom_reward_function.path="${REPO_ROOT}/docrlvr/verl_reward.py" \
  reward.custom_reward_function.name=compute_score \
  trainer.n_gpus_per_node=8 \
  trainer.nnodes=1 \
  trainer.total_epochs=1 \
  trainer.balance_batch=true \
  trainer.val_before_train=false \
  trainer.test_freq=-1 \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.max_actor_ckpt_to_keep=2 \
  trainer.resume_mode=disable \
  trainer.default_local_dir="${OUTPUT_DIR}" \
  trainer.project_name=docrlvr \
  trainer.experiment_name="docrlvr_${TASK}" \
  trainer.logger='["console"]'
