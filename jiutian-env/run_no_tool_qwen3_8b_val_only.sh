#!/usr/bin/env bash

set -euo pipefail

cd /root/work/yexuemei/verl

PYTHON_BIN=/usr/local/python3.11.14/bin/python3
export PATH=/usr/local/python3.11.14/bin:${PATH}

source /usr/local/Ascend/cann-8.5.1/set_env.sh

export PYTHONPATH="/root/work/yexuemei/verl:${PYTHONPATH:-}"
export VERL_PLATFORM=huawei
export DEVICE=npu
export VERL_USE_UV=0
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export VERL_LOGGING_LEVEL=INFO

# No E2B variables are required: this run deliberately disables tools and
# multi-turn agent execution.
MODEL_PATH=/root/work/models/Qwen3-8B
TRAIN_FILE=/root/work/yexuemei/data/e2b-agent-gsm8k-full/train-full-fixed.parquet
VAL_FILE=/root/work/yexuemei/data/e2b-agent-gsm8k-full/test-full-fixed.parquet

RUN_ID="$(date +%Y%m%d-%H%M%S)"
RUN_ROOT="/root/work/yexuemei/training-runs/no-tool-qwen3-8b-val-only-${RUN_ID}"

mkdir -p \
  "${RUN_ROOT}/logs" \
  "${RUN_ROOT}/validation" \
  "${RUN_ROOT}/environment"

echo "===== No-tool validation configuration ====="
cat <<EOF
RUN_ROOT=${RUN_ROOT}
MODEL_PATH=${MODEL_PATH}
TRAIN_FILE=${TRAIN_FILE}
VAL_FILE=${VAL_FILE}
NNODES=2
NDEVICES_PER_NODE=8
VAL_N=1
VAL_DO_SAMPLE=False
VAL_TEMPERATURE=0
MULTI_TURN=False
TOOLS=disabled
EOF

echo "===== Save environment ====="
git rev-parse HEAD > "${RUN_ROOT}/environment/verl-git-commit.txt" || true
{
  date
  uname -a
  "${PYTHON_BIN}" --version
  echo "VERL_PLATFORM=${VERL_PLATFORM}"
  echo "RAY_ADDRESS=${RAY_ADDRESS}"
} > "${RUN_ROOT}/environment/runtime-info.txt"

echo "===== Ray cluster ====="
ray status

echo "===== NPU status ====="
npu-smi info

echo "===== Input files ====="
ls -lh \
  "${MODEL_PATH}/config.json" \
  "${TRAIN_FILE}" \
  "${VAL_FILE}"

echo "===== Start deterministic no-tool validation ====="
set +e
set -o pipefail
(
  NNODES=2 \
  NDEVICES_PER_NODE=8 \
  MODEL_PATH="${MODEL_PATH}" \
  TRAIN_FILE="${TRAIN_FILE}" \
  TEST_FILE="${VAL_FILE}" \
  TRAIN_BATCH_SIZE=16 \
  PPO_MINI_BATCH_SIZE=8 \
  ROLLOUT_N=8 \
  SP_SIZE=2 \
  ROLLOUT_TP=2 \
  ROLLOUT_GPU_MEM_UTIL=0.20 \
  MAX_PROMPT_LENGTH=2048 \
  MAX_RESPONSE_LENGTH=1536 \
  PPO_MAX_TOKEN_LEN_PER_GPU=2048 \
  TOTAL_EPOCHS=1 \
  SAVE_FREQ=-1 \
  TEST_FREQ=-1 \
  PROJECT_NAME=GSPO-QWEN3-8B-NO-TOOL-VAL \
  EXPERIMENT_NAME=Qwen3-8B-NoTool-ValOnly \
  bash examples/gspo_trainer/run_qwen3_8b_fsdp.sh \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.return_raw_chat=False \
    data.validation_shuffle=False \
    trainer.logger='["console"]' \
    trainer.device=npu \
    trainer.total_training_steps=1 \
    trainer.val_before_train=True \
    trainer.val_only=True \
    trainer.log_val_generations=8 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.validation_data_dir="${RUN_ROOT}/validation" \
    trainer.default_local_dir="${RUN_ROOT}/checkpoints" \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.multi_turn.enable=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.20 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=False \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_LOGGING_LEVEL=INFO
) 2>&1 | tee "${RUN_ROOT}/logs/val-only.log"
VAL_RC=${PIPESTATUS[0]}
set -e

echo "===== Validation result ====="
grep -aE \
  'Initial validation metrics|step:0|val-.*(reward|acc)/mean@1|Traceback|RayTaskError|OutOfMemory' \
  "${RUN_ROOT}/logs/val-only.log" | tail -30 || true

echo "VAL_EXIT_CODE=${VAL_RC}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "LOG=${RUN_ROOT}/logs/val-only.log"
echo "GENERATIONS=${RUN_ROOT}/validation"

exit "${VAL_RC}"