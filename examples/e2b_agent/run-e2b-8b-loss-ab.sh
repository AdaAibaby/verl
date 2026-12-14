#!/usr/bin/env bash
# Interaction scheduler A/B test on one node with eight NPUs.
# Runs each policy in POLICIES for TARGET_STEPS steps, then prints a comparison.
#
# Usage:
#   export E2B_API_KEY='...'
#   bash examples/e2b_agent/run-e2b-8b-scheduler-ab.sh

set -euo pipefail

cd /root/work/sll/verl/verl

PYTHON_BIN=/usr/local/python3.11.14/bin/python3
export PATH=/usr/local/python3.11.14/bin:${PATH}

source /usr/local/Ascend/cann-8.5.1/set_env.sh

export PYTHONPATH="/root/work/sll/verl/verl:${PYTHONPATH:-}"
export VERL_PLATFORM=huawei
export DEVICE=npu
export VERL_USE_UV=0
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export VERL_LOGGING_LEVEL=INFO
export MPLBACKEND=Agg
export RAY_USAGE_STATS_ENABLED=0
export RAY_USAGE_STATS_PROMPT_ENABLED=0

# Keep allocator behavior consistent with the verified training configuration.
unset PYTORCH_NPU_ALLOC_CONF

export E2B_API_URL="${E2B_API_URL:-https://dev-e2b.xiaobei.top}"
export E2B_DOMAIN="${E2B_DOMAIN:-dev-e2b.xiaobei.top}"
export E2B_PROXY="${E2B_PROXY:-http://10.202.9.50:3928}"
export E2B_API_KEY=e2b_4291fc7c3dabdebbd3c0d12151d4e3762a55
: "${E2B_API_KEY:?请通过平台 Secret 或 export E2B_API_KEY=... 设置密钥}"

MODEL_PATH="${MODEL_PATH:-/root/work/models/Qwen3-8B}"
TRAINER_SCRIPT="${TRAINER_SCRIPT:-examples/gspo_trainer/run_qwen3_8b_fsdp.sh}"

TRAIN_FILE="${TRAIN_FILE:-/root/work/sll/data/e2b-agent-gsm8k-full/train-full-fixed.parquet}"
VAL_FILE="${VAL_FILE:-/root/work/sll/data/e2b-agent-gsm8k-full/test-full-fixed.parquet}"
TOOL_CONFIG="${TOOL_CONFIG:-/root/work/sll/verl/verl/examples/e2b_agent/tool_config.yaml}"

# A/B experiment configuration.
POLICIES="${POLICIES:-static_lane bubble_fill}"
TARGET_STEPS="${TARGET_STEPS:-2}"
LOSS_MODE="${LOSS_MODE:-vanilla}"

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}"
ROLLOUT_N="${ROLLOUT_N:-8}"

AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-1}"
MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-2}"

MAX_RESIDENT_TRAJECTORIES="${MAX_RESIDENT_TRAJECTORIES:-32}"
MAX_GENERATION_CONCURRENCY="${MAX_GENERATION_CONCURRENCY:-8}"
MAX_TOOL_CONCURRENCY="${MAX_TOOL_CONCURRENCY:-8}"

# One node, eight NPUs.
TRAIN_NNODES="${TRAIN_NNODES:-1}"
NPU_PER_NODE="${NPU_PER_NODE:-8}"

SP_SIZE="${SP_SIZE:-2}"
ROLLOUT_TP="${ROLLOUT_TP:-2}"
ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.40}"

MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1536}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-3072}"

# A single-node task may not receive RANK from the platform.
export RANK="${RANK:-0}"
CLUSTER_RANK="${RANK}"

RAYSTART_SCRIPT="${RAYSTART_SCRIPT:-/root/work/raystart.py}"
RAY_HEAD_ADDRESS="${RAY_HEAD_ADDRESS:-127.0.0.1:6379}"
RAY_CLUSTER_TIMEOUT="${RAY_CLUSTER_TIMEOUT:-1200}"

EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/root/work/sll/exp}"
AUTO_RUN_ID_SCRIPT="${AUTO_RUN_ID_SCRIPT:-${EXPERIMENT_ROOT}/auto_run_id.py}"
RUN_ID_PREFIX="${RUN_ID_PREFIX:-e2bsched}"

# Generate one run ID automatically unless explicitly provided.
if [ -z "${RUN_ID:-}" ]; then
  test -f "${AUTO_RUN_ID_SCRIPT}"
  RUN_ID="$(
    "${PYTHON_BIN}" \
      "${AUTO_RUN_ID_SCRIPT}" \
      "${RUN_ID_PREFIX}"
  )"
fi
export RUN_ID

AB_ROOT="${EXPERIMENT_ROOT}/e2b-scheduler-ab-${RUN_ID}"
CLUSTER_RESULT_FILE="${AB_ROOT}/cluster-result.env"

export TRAIN_NNODES
export NPU_PER_NODE
export RAY_CLUSTER_TIMEOUT

echo "Resolved RUN_ID=${RUN_ID}"
echo "AB_ROOT=${AB_ROOT}"

echo "===== Install runtime dependencies ====="
bash /root/work/sll/verl/verl/jiutian-env/install-verl-runtim.sh
bash /root/work/sll/verl/verl/jiutian-env/install_e2b_matplotlib_offline.sh

mkdir -p "${AB_ROOT}/logs"

if [ -e "${CLUSTER_RESULT_FILE}" ]; then
  echo "RUN_ID=${RUN_ID} 已存在完成状态，请更换 RUN_ID：${CLUSTER_RESULT_FILE}" >&2
  exit 2
fi

publish_cluster_result() {
  local exit_code=$?
  local result_tmp="${CLUSTER_RESULT_FILE}.$$"

  trap - EXIT

  printf 'CLUSTER_EXIT_CODE=%s\n' "${exit_code}" > "${result_tmp}"
  mv -f "${result_tmp}" "${CLUSTER_RESULT_FILE}"

  exit "${exit_code}"
}

if [ "${CLUSTER_RANK}" = "0" ]; then
  trap publish_cluster_result EXIT
fi

echo "===== Start Ray node ====="
echo "RANK=${CLUSTER_RANK}"
echo "TRAIN_NNODES=${TRAIN_NNODES}"
echo "NPU_PER_NODE=${NPU_PER_NODE}"

test -f "${RAYSTART_SCRIPT}"

RAYSTART_LOG="${AB_ROOT}/logs/raystart-${CLUSTER_RANK}.launcher.log"

setsid -f \
  "${PYTHON_BIN}" \
  "${RAYSTART_SCRIPT}" \
  > "${RAYSTART_LOG}" 2>&1

echo "RAYSTART_LOG=${RAYSTART_LOG}"

# This branch is retained so the script can still be overridden for multi-node
# experiments, although the default configuration is now one node.
if [ "${CLUSTER_RANK}" != "0" ]; then
  echo "Worker rank ${CLUSTER_RANK} waiting for ${CLUSTER_RESULT_FILE}"

  while [ ! -f "${CLUSTER_RESULT_FILE}" ]; do
    sleep 5
  done

  # shellcheck disable=SC1090
  source "${CLUSTER_RESULT_FILE}"
  exit "${CLUSTER_EXIT_CODE}"
fi

export RAY_ADDRESS="${RAY_HEAD_ADDRESS}"

echo "===== Wait for ${TRAIN_NNODES}-node Ray cluster ====="

"${PYTHON_BIN}" - <<'PY' 2>&1 | tee "${AB_ROOT}/logs/ray-cluster-check.log"
import os
import time

import ray


address = os.environ["RAY_ADDRESS"]
expected_nodes = int(os.environ["TRAIN_NNODES"])
npu_per_node = float(os.environ["NPU_PER_NODE"])
timeout = float(os.environ["RAY_CLUSTER_TIMEOUT"])

deadline = time.monotonic() + timeout
last_error = None

while time.monotonic() < deadline:
    try:
        if not ray.is_initialized():
            ray.init(
                address=address,
                logging_level="WARNING",
            )

        alive = [
            node
            for node in ray.nodes()
            if node.get("Alive")
        ]

        topology = {
            node.get("NodeManagerAddress"):
                node.get("Resources", {}).get("NPU", 0)
            for node in alive
        }

        print(
            f"Ray topology: {topology}",
            flush=True,
        )

        topology_ready = (
            len(topology) == expected_nodes
            and all(
                value == npu_per_node
                for value in topology.values()
            )
        )

        if topology_ready:
            print(
                f"RAY_CLUSTER_READY "
                f"address={address} "
                f"topology={topology}",
                flush=True,
            )
            ray.shutdown()
            break

        last_error = (
            f"expected {expected_nodes} nodes "
            f"x {npu_per_node:g} NPU, "
            f"got {topology}"
        )

    except Exception as exc:
        last_error = repr(exc)

        if ray.is_initialized():
            ray.shutdown()

    time.sleep(5)

else:
    raise TimeoutError(
        f"Ray cluster was not ready within "
        f"{timeout:g}s: {last_error}"
    )
PY

echo "===== Experiment configuration ====="

cat <<EOF | tee "${AB_ROOT}/config.txt"
RUN_ID=${RUN_ID}
POLICIES=${POLICIES}
MODEL_PATH=${MODEL_PATH}
TRAINER_SCRIPT=${TRAINER_SCRIPT}
TRAIN_NNODES=${TRAIN_NNODES}
NPU_PER_NODE=${NPU_PER_NODE}
TOTAL_NPUS=$((TRAIN_NNODES * NPU_PER_NODE))
TARGET_STEPS=${TARGET_STEPS}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE}
ROLLOUT_N=${ROLLOUT_N}
SP_SIZE=${SP_SIZE}
ROLLOUT_TP=${ROLLOUT_TP}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL}
AGENT_NUM_WORKERS=${AGENT_NUM_WORKERS}
MAX_ASSISTANT_TURNS=${MAX_ASSISTANT_TURNS}
MAX_RESIDENT_TRAJECTORIES=${MAX_RESIDENT_TRAJECTORIES}
MAX_GENERATION_CONCURRENCY=${MAX_GENERATION_CONCURRENCY}
MAX_TOOL_CONCURRENCY=${MAX_TOOL_CONCURRENCY}
RAY_ADDRESS=${RAY_ADDRESS}
VERL_GIT_COMMIT=$(git rev-parse HEAD)
EOF

test -f "${MODEL_PATH}/config.json"
test -f "${TRAINER_SCRIPT}"
test -f "${TRAIN_FILE}"
test -f "${VAL_FILE}"
test -f "${TOOL_CONFIG}"

echo "===== E2B preflight ====="

"${PYTHON_BIN}" \
  -m verl.tools.e2b_preflight \
  --tool-config "${TOOL_CONFIG}" \
  2>&1 | tee "${AB_ROOT}/logs/e2b-preflight.log"

COMPARE_ARGS=()
AB_STATUS=0

for POLICY in ${POLICIES}; do
  RUN_ROOT="${AB_ROOT}/${POLICY}"

  mkdir -p \
    "${RUN_ROOT}/rollouts" \
    "${RUN_ROOT}/checkpoints"

  echo "===== Run policy=${POLICY} ====="

  # Whole-run wall clock, including actor startup and model loading.
  POLICY_START_EPOCH="$(date +%s.%N)"

  set +e

  (
    NNODES="${TRAIN_NNODES}" \
    NPUS_PER_NODE="${NPU_PER_NODE}" \
    NDEVICES_PER_NODE="${NPU_PER_NODE}" \
    MODEL_PATH="${MODEL_PATH}" \
    TRAIN_FILE="${TRAIN_FILE}" \
    TEST_FILE="${VAL_FILE}" \
    TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
    PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE}" \
    ROLLOUT_N="${ROLLOUT_N}" \
    SP_SIZE="${SP_SIZE}" \
    ROLLOUT_TP="${ROLLOUT_TP}" \
    ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL}" \
    MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH}" \
    MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH}" \
    PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
    TOTAL_EPOCHS=1 \
    SAVE_FREQ=-1 \
    TEST_FREQ=-1 \
    PROJECT_NAME=E2B-SCHEDULER-AB \
    EXPERIMENT_NAME="Qwen3-8B-${POLICY}" \
    bash "${TRAINER_SCRIPT}" \
      data.train_files="${TRAIN_FILE}" \
      data.val_files="${VAL_FILE}" \
      data.return_raw_chat=True \
      data.seed="${DATA_SEED:-1}" \
      trainer.logger='["console"]' \
      trainer.device=npu \
      trainer.total_training_steps="${TARGET_STEPS}" \
      trainer.val_before_train="${VAL_BEFORE_TRAIN:-False}" \
      trainer.val_only=False \
      trainer.test_freq="${TEST_FREQ:--1}" \
      trainer.save_freq=-1 \
      trainer.rollout_data_dir="${RUN_ROOT}/rollouts" \
      trainer.validation_data_dir="${RUN_ROOT}/validation" \
      trainer.default_local_dir="${RUN_ROOT}/checkpoints" \
      actor_rollout_ref.rollout.mode=async \
      actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
      actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}" \
      actor_rollout_ref.rollout.enforce_eager=True \
      actor_rollout_ref.rollout.multi_turn.enable=True \
      actor_rollout_ref.rollout.multi_turn.format=hermes \
      actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
      actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
      actor_rollout_ref.rollout.multi_turn.max_assistant_turns="${MAX_ASSISTANT_TURNS}" \
      actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
      actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
      actor_rollout_ref.rollout.agent.num_workers="${AGENT_NUM_WORKERS}" \
      actor_rollout_ref.rollout.interaction_scheduler.policy="${POLICY}" \
      actor_rollout_ref.actor.policy_loss.loss_mode="${LOSS_MODE}" \
      actor_rollout_ref.actor.loss_agg_mode="${LOSS_AGG_MODE:-seq-mean-token-mean}" \
      actor_rollout_ref.rollout.interaction_scheduler.max_resident_trajectories="${MAX_RESIDENT_TRAJECTORIES}" \
      actor_rollout_ref.rollout.interaction_scheduler.max_generation_concurrency="${MAX_GENERATION_CONCURRENCY}" \
      actor_rollout_ref.rollout.interaction_scheduler.max_tool_concurrency="${MAX_TOOL_CONCURRENCY}" \
      actor_rollout_ref.actor.use_torch_compile=False \
      actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
      +ray_kwargs.ray_init.address="${RAY_ADDRESS}" \
      +ray_kwargs.ray_init.runtime_env.env_vars.VERL_LOGGING_LEVEL=INFO

  ) 2>&1 | tee "${RUN_ROOT}/train.log"

  TRAIN_RC=${PIPESTATUS[0]}

  set -e

  POLICY_WALL_TIME="$(
    awk \
      -v s="${POLICY_START_EPOCH}" \
      -v e="$(date +%s.%N)" \
      'BEGIN {printf "%.1f", e - s}'
  )"

  echo \
    "EXPERIMENT_WALL_TIME_SECONDS=${POLICY_WALL_TIME}" \
    | tee -a "${RUN_ROOT}/train.log"

  echo \
    "policy=${POLICY} TRAIN_EXIT_CODE=${TRAIN_RC} EXPERIMENT_WALL_TIME_SECONDS=${POLICY_WALL_TIME}" \
    | tee -a "${AB_ROOT}/exit-codes.txt"

  if [ "${TRAIN_RC}" -ne 0 ]; then
    AB_STATUS=1
  fi

  COMPARE_ARGS+=(
    "${POLICY}=${RUN_ROOT}/train.log"
  )
done

echo "===== Scheduler A/B comparison ====="

"${PYTHON_BIN}" \
  examples/e2b_agent/compare_scheduler_runs.py \
  "${COMPARE_ARGS[@]}" \
  | tee "${AB_ROOT}/comparison.md"

echo "AB_ROOT=${AB_ROOT}"

exit "${AB_STATUS}"
