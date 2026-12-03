#!/usr/bin/env bash
# Interaction scheduler A/B: runs each policy in POLICIES for 2 steps, then prints the comparison table.
#   POLICIES="static_lane bubble_fill disabled" bash examples/e2b_agent/run-e2b-8b-scheduler-ab.sh

set -euo pipefail

cd /root/work/yexuemei/verl

PYTHON_BIN=/usr/local/python3.11.14/bin/python3
export PATH=/usr/local/python3.11.14/bin:${PATH}

source /usr/local/Ascend/cann-8.5.1/set_env.sh

export PYTHONPATH="/root/work/yexuemei/verl:${PYTHONPATH:-}"

export VERL_PLATFORM=huawei
export DEVICE=npu
export VERL_USE_UV=0
export RAY_ADDRESS=auto
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export VERL_LOGGING_LEVEL=INFO
export MPLBACKEND=Agg

export E2B_API_URL="${E2B_API_URL:-https://dev-e2b.xiaobei.top}"
export E2B_DOMAIN="${E2B_DOMAIN:-dev-e2b.xiaobei.top}"
export E2B_PROXY="${E2B_PROXY:-http://10.202.9.50:3928}"

: "${E2B_API_KEY:?请先通过九天 Secret 或 export E2B_API_KEY=... 设置密钥}"

MODEL_PATH=/root/work/models/Qwen3-8B
TRAIN_FILE=/root/work/yexuemei/data/e2b-agent-gsm8k-full/train-full-fixed.parquet
VAL_FILE=/root/work/yexuemei/data/e2b-agent-gsm8k-full/test-full-fixed.parquet
TOOL_CONFIG=/root/work/yexuemei/verl/examples/e2b_agent/tool_config.yaml

POLICIES="${POLICIES:-static_lane bubble_fill}"
TARGET_STEPS="${TARGET_STEPS:-2}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
ROLLOUT_N="${ROLLOUT_N:-8}"
AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-1}"
MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-2}"
MAX_RESIDENT_TRAJECTORIES="${MAX_RESIDENT_TRAJECTORIES:-32}"
MAX_GENERATION_CONCURRENCY="${MAX_GENERATION_CONCURRENCY:-8}"
MAX_TOOL_CONCURRENCY="${MAX_TOOL_CONCURRENCY:-1}"

AB_ROOT="/root/work/yexuemei/training-runs/e2b-scheduler-ab-$(date +%Y%m%d-%H%M%S)"
mkdir -p "${AB_ROOT}"

cat <<EOF | tee "${AB_ROOT}/config.txt"
POLICIES=${POLICIES}
TARGET_STEPS=${TARGET_STEPS}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}
ROLLOUT_N=${ROLLOUT_N}
AGENT_NUM_WORKERS=${AGENT_NUM_WORKERS}
MAX_ASSISTANT_TURNS=${MAX_ASSISTANT_TURNS}
MAX_RESIDENT_TRAJECTORIES=${MAX_RESIDENT_TRAJECTORIES}
MAX_GENERATION_CONCURRENCY=${MAX_GENERATION_CONCURRENCY}
MAX_TOOL_CONCURRENCY=${MAX_TOOL_CONCURRENCY}
VERL_GIT_COMMIT=$(git rev-parse HEAD)
EOF

"${PYTHON_BIN}" -m verl.tools.e2b_preflight --tool-config "${TOOL_CONFIG}" 2>&1 | tee "${AB_ROOT}/e2b-preflight.log"

COMPARE_ARGS=()
for POLICY in ${POLICIES}; do
  RUN_ROOT="${AB_ROOT}/${POLICY}"
  mkdir -p "${RUN_ROOT}/rollouts"
  echo "===== Run policy=${POLICY} ====="

  # Whole-run wall clock, including Ray actor startup and model loading.
  POLICY_START_EPOCH="$(date +%s.%N)"
  set +e
  (
    NNODES=2 \
    NDEVICES_PER_NODE=4 \
    MODEL_PATH="${MODEL_PATH}" \
    TRAIN_FILE="${TRAIN_FILE}" \
    TEST_FILE="${VAL_FILE}" \
    TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
    PPO_MINI_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
    ROLLOUT_N="${ROLLOUT_N}" \
    SP_SIZE=2 \
    ROLLOUT_TP=2 \
    ROLLOUT_GPU_MEM_UTIL=0.40 \
    MAX_PROMPT_LENGTH=2048 \
    MAX_RESPONSE_LENGTH=1536 \
    PPO_MAX_TOKEN_LEN_PER_GPU=3072 \
    TOTAL_EPOCHS=1 \
    SAVE_FREQ=-1 \
    TEST_FREQ=-1 \
    PROJECT_NAME=E2B-SCHEDULER-AB \
    EXPERIMENT_NAME="Qwen3-8B-${POLICY}" \
    bash examples/gspo_trainer/run_qwen3_8b_fsdp.sh \
      data.train_files="${TRAIN_FILE}" \
      data.val_files="${VAL_FILE}" \
      data.return_raw_chat=True \
      trainer.logger='["console"]' \
      trainer.device=npu \
      trainer.total_training_steps="${TARGET_STEPS}" \
      trainer.val_before_train=False \
      trainer.test_freq=-1 \
      trainer.save_freq=-1 \
      trainer.rollout_data_dir="${RUN_ROOT}/rollouts" \
      trainer.default_local_dir="${RUN_ROOT}/checkpoints" \
      actor_rollout_ref.rollout.mode=async \
      actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
      actor_rollout_ref.rollout.multi_turn.enable=True \
      actor_rollout_ref.rollout.multi_turn.format=hermes \
      actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
      actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
      actor_rollout_ref.rollout.multi_turn.max_assistant_turns="${MAX_ASSISTANT_TURNS}" \
      actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
      actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
      actor_rollout_ref.rollout.agent.num_workers="${AGENT_NUM_WORKERS}" \
      actor_rollout_ref.rollout.interaction_scheduler.policy="${POLICY}" \
      actor_rollout_ref.rollout.interaction_scheduler.max_resident_trajectories="${MAX_RESIDENT_TRAJECTORIES}" \
      actor_rollout_ref.rollout.interaction_scheduler.max_generation_concurrency="${MAX_GENERATION_CONCURRENCY}" \
      actor_rollout_ref.rollout.interaction_scheduler.max_tool_concurrency="${MAX_TOOL_CONCURRENCY}" \
      actor_rollout_ref.rollout.enforce_eager=True \
      actor_rollout_ref.rollout.gpu_memory_utilization=0.40 \
      actor_rollout_ref.actor.use_torch_compile=False \
      actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
      +ray_kwargs.ray_init.runtime_env.env_vars.VERL_LOGGING_LEVEL=INFO
  ) 2>&1 | tee "${RUN_ROOT}/train.log"
  TRAIN_RC=${PIPESTATUS[0]}
  set -e
  POLICY_WALL_TIME="$(awk -v s="${POLICY_START_EPOCH}" -v e="$(date +%s.%N)" 'BEGIN {printf "%.1f", e - s}')"
  echo "EXPERIMENT_WALL_TIME_SECONDS=${POLICY_WALL_TIME}" | tee -a "${RUN_ROOT}/train.log"
  echo "policy=${POLICY} TRAIN_EXIT_CODE=${TRAIN_RC} EXPERIMENT_WALL_TIME_SECONDS=${POLICY_WALL_TIME}" \
    | tee -a "${AB_ROOT}/exit-codes.txt"

  COMPARE_ARGS+=("${POLICY}=${RUN_ROOT}/train.log")
done

echo "===== Scheduler A/B comparison ====="
"${PYTHON_BIN}" examples/e2b_agent/compare_scheduler_runs.py "${COMPARE_ARGS[@]}" | tee "${AB_ROOT}/comparison.md"
echo "AB_ROOT=${AB_ROOT}"
