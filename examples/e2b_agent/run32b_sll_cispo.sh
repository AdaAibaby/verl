#!/usr/bin/env bash
#
# CISPO arm (single node). CISPO is the algorithm MiniMax-M4 uses.
#
# Arm cispo of the single-node CISPO-vs-GSPO comparison. Both arms run the
# identical recipe from run32b_sll.sh (1 node x 8 NPU, train_batch_size=32,
# rollout_n=8 -> 32 groups of 8 per step) and differ only in:
#
#   arm      loss_mode  clip_ratio_low  clip_ratio_high
#   gspo     gspo       3e-4            4e-4
#   cispo    cispo      10              0.2
#
# The clip ratios MUST move with the loss mode. GSPO's 3e-4/4e-4 window is a
# sequence-level setting; applied to CISPO's token-level IS weights it clamps
# essentially every token, and because CISPO stop-grads the clipped ratio the
# objective silently degenerates into REINFORCE with no IS correction. That is
# the same trap that crippled the earlier 8B GRPO arm (see loss_ab/README.md),
# so this is a two-knob change by necessity, not a single-variable one.
#
# loss_agg_mode stays seq-mean-token-mean in both arms. Note this differs from
# MiniMax-M4 section 6.2.2, which normalizes CISPO by the total token count
# (token-mean); set LOSS_AGG_MODE=token-mean to follow the paper instead, at the
# cost of no longer matching the GSPO arm.
#
# Why the control arm is re-run instead of reusing the 2026-11-26 delivery run:
# that run was 4 nodes x 8 NPU with SP_SIZE=4 and gpu_memory_utilization=0.20.
# Only 8 cards are available now, so SP_SIZE=2 and util=0.15. Comparing a new
# 8-card CISPO arm against the 32-card GSPO run would confound the algorithm
# with the parallel layout.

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

# Keep the allocator behavior identical to the manually verified run.  A
# process-wide allocator override is inherited by vLLM workers and has caused
# initialization/fragmentation problems with this torch_npu build.
unset PYTORCH_NPU_ALLOC_CONF

export E2B_API_URL="${E2B_API_URL:-https://dev-e2b.xiaobei.top}"
export E2B_DOMAIN="${E2B_DOMAIN:-dev-e2b.xiaobei.top}"
export E2B_PROXY="${E2B_PROXY:-http://10.202.9.50:3928}"
export E2B_API_KEY="${E2B_API_KEY:-e2b_4291fc7c3dabdebbd3c0d12151d4e3762a55}"
if [ "${ENABLE_TOOLS:-1}" != "0" ]; then
  : "${E2B_API_KEY:?请通过九天 Secret 或 export E2B_API_KEY=... 设置密钥}"
fi

MODEL_PATH=/root/work/models/Qwen3-32B
TRAINER_SCRIPT=examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh
TRAIN_FILE=/root/work/sll/data/e2b-agent-gsm8k-full/train-full-fixed.parquet
VAL_FILE=/root/work/sll/data/e2b-agent-gsm8k-full/test-full-fixed.parquet
TOOL_CONFIG=/root/work/sll/verl/verl/examples/e2b_agent/tool_config.yaml

TARGET_STEPS="${TARGET_STEPS:-30}"

# --- arm definition -----------------------------------------------------
export LOSS_MODE="${LOSS_MODE:-cispo}"
export LOSS_AGG_MODE="${LOSS_AGG_MODE:-seq-mean-token-mean}"
export CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-10}"
export CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-0.2}"
export DATA_SEED="${DATA_SEED:-1}"
# ENABLE_TOOLS=0 runs the same recipe with the python tool switched off:
#   - no E2B dependency at all (no preflight, no sandbox)
#   - single_turn_agent instead of tool_agent, multi_turn disabled
# That group is the floor for the GPU-bubble decomposition: subtracting its
# per-step time from the agentic group of the same recipe isolates how much
# of a step is spent waiting on tool calls. It also gives a same-config
# GSM8K accuracy baseline, which the single 95.30% figure from the
# 2026-11-26 delivery run cannot serve as on its own.
export ENABLE_TOOLS="${ENABLE_TOOLS:-1}"
# ------------------------------------------------------------------------
VALIDATION_FREQ="${VALIDATION_FREQ:-10}"
# No checkpoints. Not a preference: one Qwen3-32B checkpoint with optimizer
# state measures 367 GiB on this cluster, and /root/work has 1.1 TiB free at
# 98% used. Two groups x two saves would overrun the volume, and a volume that
# fills mid-run fails the job inside the checkpoint write, which is worse than
# having no checkpoint at all.
#
# What this costs: a crash restarts from step 0, and the exact per-sync update
# density (density_between_checkpoints in verl/utils/update_density.py) needs
# two adjacent checkpoints, i.e. 734 GiB, which is equally unavailable. The
# online probe (VERL_UPDATE_DENSITY=1) is the only route to that number until
# the volume frees up.
#
# What it does not cost: anything in the training math. save_freq only controls
# writing to disk; gradients, data order and every logged metric are identical
# either way.
#
# Rollouts are still dumped every step -- ray_trainer calls _log_rollout_data
# unconditionally whenever trainer.rollout_data_dir is set -- and those are what
# the offline group-collapse decomposition reads.
SAVE_FREQ="${SAVE_FREQ:--1}"
AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-30}"

# The block below is pinned for one node x 8 NPU. Every value is overridable so
# the same script can be submitted as a multi-node training task: on two nodes
# the rollout engine count doubles, which is the whole point of going wider.
# Measured on one node, a single trajectory took about 7.5 minutes against 239 s
# for a full 32-trajectory step on the four-node delivery run -- roughly 48x
# slower, far more than the 4x the card count explains, because one vLLM replica
# has to serialize all 32 concurrent sequences.
TRAIN_NNODES="${TRAIN_NNODES:-1}"
NPU_PER_NODE="${NPU_PER_NODE:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-4}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-1024}"
ACTOR_MODEL_DTYPE="${ACTOR_MODEL_DTYPE:-fp32}"
ACTOR_OFFLOAD_POLICY="${ACTOR_OFFLOAD_POLICY:-False}"
ROLLOUT_N="${ROLLOUT_N:-8}"
SP_SIZE="${SP_SIZE:-2}"
ROLLOUT_TP="${ROLLOUT_TP:-8}"
ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.15}"
MAX_PROMPT_LENGTH=2048
MAX_RESPONSE_LENGTH=1024
MAX_MODEL_LEN=3072

CLUSTER_RANK="${RANK:-0}"
RAYSTART_SCRIPT="${RAYSTART_SCRIPT:-/root/work/raystart.py}"

# On a single node Ray is started locally instead of through raystart.py, which
# only supports the multi-node case: it computes total_nodes = WORLD_SIZE - 1,
# assuming rank 0 is the head and the rest are workers, so a one-instance
# environment (WORLD_SIZE=1) yields 0 and it exits with
# "Invalid total nodes: 0. WORLD_SIZE must be > 1" without ever starting a head.
# run32b_sll.sh declared TRAIN_NNODES=1 but still routed Ray through
# raystart.py, so that path had never actually run; the delivery run was four
# nodes and never reached it.
#
# Verified on this cluster: a plain `ray start --head` reports 0.0/8.0 NPU, so
# Ray auto-detects the Ascend devices and no --resources override is needed.
RAY_HEAD_ADDRESS="${RAY_HEAD_ADDRESS:-127.0.0.1:6379}"
RAY_LOCAL_TEMP_DIR="${RAY_LOCAL_TEMP_DIR:-/tmp/ray_local_rank${RANK:-0}}"
RAY_CLUSTER_TIMEOUT="${RAY_CLUSTER_TIMEOUT:-1200}"

EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/root/work/sll/exp}"
AUTO_RUN_ID_SCRIPT="${AUTO_RUN_ID_SCRIPT:-${EXPERIMENT_ROOT}/auto_run_id.py}"
RUN_ID_PREFIX="${RUN_ID_PREFIX:-e2b32bcispo1n}"

: "${RANK:?四机启动时平台必须为每个节点设置 RANK，主节点为 0}"

if [ -z "${RUN_ID:-}" ]; then
  test -f "${AUTO_RUN_ID_SCRIPT}"
  RUN_ID="$("${PYTHON_BIN}" "${AUTO_RUN_ID_SCRIPT}" "${RUN_ID_PREFIX}")"
fi
export RUN_ID

if [ "${ENABLE_TOOLS}" != "0" ]; then TOOL_TAG=tool; else TOOL_TAG=notool; fi
RUN_ROOT="${EXPERIMENT_ROOT}/e2b-${LOSS_MODE}-${TOOL_TAG}-32b-1node-${TARGET_STEPS}steps-${RUN_ID}"
TENSORBOARD_DIR="${RUN_ROOT}/tensorboard"
CLUSTER_RESULT_FILE="${RUN_ROOT}/cluster-result.env"

export RUN_ROOT TARGET_STEPS TENSORBOARD_DIR
export TRAIN_NNODES NPU_PER_NODE RAY_CLUSTER_TIMEOUT

echo "Resolved RUN_ID=${RUN_ID}"
echo "RUN_ROOT=${RUN_ROOT}"

bash /root/work/sll/verl/verl/jiutian-env/install-verl-runtim.sh
bash /root/work/sll/verl/verl/jiutian-env/install_e2b_matplotlib_offline.sh

mkdir -p \
  "${RUN_ROOT}/logs" \
  "${RUN_ROOT}/validation" \
  "${RUN_ROOT}/rollouts" \
  "${RUN_ROOT}/checkpoints" \
  "${RUN_ROOT}/metrics" \
  "${RUN_ROOT}/plots" \
  "${RUN_ROOT}/environment" \
  "${TENSORBOARD_DIR}"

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
echo "RANK=${CLUSTER_RANK} TRAIN_NNODES=${TRAIN_NNODES} NPU_PER_NODE=${NPU_PER_NODE}"
if [ "${TRAIN_NNODES}" = "1" ]; then
  # Local head. Reuse an already-running cluster rather than failing, so a
  # retry after a mid-run crash does not need a manual `ray stop` first.
  if ray status --address "${RAY_HEAD_ADDRESS}" > /dev/null 2>&1; then
    echo "Reusing the Ray cluster already listening on ${RAY_HEAD_ADDRESS}"
  else
    RAY_HEAD_LOG="${RUN_ROOT}/logs/ray-head.log"
    echo "RAY_HEAD_LOG=${RAY_HEAD_LOG}"
    ray start --head \
      --port="${RAY_HEAD_ADDRESS##*:}" \
      --temp-dir="${RAY_LOCAL_TEMP_DIR}" \
      --dashboard-host=0.0.0.0 \
      > "${RAY_HEAD_LOG}" 2>&1
  fi
else
  test -f "${RAYSTART_SCRIPT}"
  RAYSTART_LOG="${RUN_ROOT}/logs/raystart-${CLUSTER_RANK}.launcher.log"
  setsid -f "${PYTHON_BIN}" "${RAYSTART_SCRIPT}" > "${RAYSTART_LOG}" 2>&1
  echo "RAYSTART_LOG=${RAYSTART_LOG}"
fi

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
"${PYTHON_BIN}" - <<'PY' 2>&1 | tee "${RUN_ROOT}/logs/ray-cluster-check.log"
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
            ray.init(address=address, logging_level="WARNING")
        alive = [node for node in ray.nodes() if node.get("Alive")]
        topology = {
            node.get("NodeManagerAddress"): node.get("Resources", {}).get("NPU", 0)
            for node in alive
        }
        print(f"Ray topology: {topology}", flush=True)
        if len(topology) == expected_nodes and all(value == npu_per_node for value in topology.values()):
            print(f"RAY_CLUSTER_READY address={address} topology={topology}", flush=True)
            ray.shutdown()
            break
        last_error = f"expected {expected_nodes} nodes x {npu_per_node:g} NPU, got {topology}"
    except Exception as exc:
        last_error = repr(exc)
        if ray.is_initialized():
            ray.shutdown()
    time.sleep(5)
else:
    raise TimeoutError(f"Ray cluster was not ready within {timeout:g}s: {last_error}")
PY

echo "===== 32B configuration ====="
cat <<EOF
MODEL_PATH=${MODEL_PATH}
TRAINER_SCRIPT=${TRAINER_SCRIPT}
TRAIN_NNODES=${TRAIN_NNODES}
NPU_PER_NODE=${NPU_PER_NODE}
TOTAL_NPUS=$((TRAIN_NNODES * NPU_PER_NODE))
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU}
ACTOR_MODEL_DTYPE=${ACTOR_MODEL_DTYPE}
ACTOR_OFFLOAD_POLICY=${ACTOR_OFFLOAD_POLICY}
ROLLOUT_N=${ROLLOUT_N}
SP_SIZE=${SP_SIZE}
ROLLOUT_TP=${ROLLOUT_TP}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH}
MAX_MODEL_LEN=${MAX_MODEL_LEN}
TARGET_STEPS=${TARGET_STEPS}
RUN_ROOT=${RUN_ROOT}
RAY_ADDRESS=${RAY_ADDRESS}
EOF

test -f "${MODEL_PATH}/config.json"
test -f "${TRAINER_SCRIPT}"
test -f "${TRAIN_FILE}"
test -f "${VAL_FILE}"
if [ "${ENABLE_TOOLS}" != "0" ]; then test -f "${TOOL_CONFIG}"; fi

echo "===== Arm definition ====="
echo "LOSS_MODE=${LOSS_MODE} LOSS_AGG_MODE=${LOSS_AGG_MODE}"
echo "CLIP_RATIO_LOW=${CLIP_RATIO_LOW} CLIP_RATIO_HIGH=${CLIP_RATIO_HIGH}"
echo "DATA_SEED=${DATA_SEED} TARGET_STEPS=${TARGET_STEPS}"
echo "NODES=${TRAIN_NNODES} NPU_PER_NODE=${NPU_PER_NODE} BATCH=${TRAIN_BATCH_SIZE} ROLLOUT_N=${ROLLOUT_N}"
echo "ENABLE_TOOLS=${ENABLE_TOOLS}"

if [ "${ENABLE_TOOLS}" != "0" ]; then
  echo "===== E2B preflight ====="
  "${PYTHON_BIN}" -m verl.tools.e2b_preflight \
    --tool-config "${TOOL_CONFIG}" \
    2>&1 | tee "${RUN_ROOT}/logs/e2b-preflight.log"
else
  echo "===== E2B preflight skipped (ENABLE_TOOLS=0) ====="
fi

if [ "${ENABLE_TOOLS}" != "0" ]; then
  TOOL_ARGS=(
    actor_rollout_ref.rollout.multi_turn.enable=True
    actor_rollout_ref.rollout.multi_turn.format=hermes
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}"
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=2
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent
    actor_rollout_ref.rollout.agent.num_workers="${AGENT_NUM_WORKERS}"
  )
  RUN_KIND="Agentic ${LOSS_MODE}"
else
  # single_turn_agent is the config default; name it anyway so the log is
  # explicit about which loop ran.
  TOOL_ARGS=(
    actor_rollout_ref.rollout.multi_turn.enable=False
    actor_rollout_ref.rollout.agent.default_agent_loop=single_turn_agent
    actor_rollout_ref.rollout.agent.num_workers="${AGENT_NUM_WORKERS}"
  )
  RUN_KIND="NoTool ${LOSS_MODE}"
fi

echo "===== Start Qwen3-32B ${RUN_KIND} training ====="
set +e
set -o pipefail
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
  TOTAL_EPOCHS=1 \
  SAVE_FREQ="${SAVE_FREQ}" \
  TEST_FREQ="${VALIDATION_FREQ}" \
  PROJECT_NAME=E2B-CISPO-QWEN3-32B-1NODE \
  EXPERIMENT_NAME="Qwen3-32B-E2B-${LOSS_MODE}-1node-${TARGET_STEPS}Steps" \
  bash "${TRAINER_SCRIPT}" \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.return_raw_chat=True \
    data.validation_shuffle=False \
    trainer.logger='["console","tensorboard"]' \
    trainer.device=npu \
    trainer.total_training_steps="${TARGET_STEPS}" \
    trainer.val_before_train=False \
    trainer.val_only=False \
    trainer.log_val_generations=8 \
    trainer.test_freq="${VALIDATION_FREQ}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.validation_data_dir="${RUN_ROOT}/validation" \
    trainer.rollout_data_dir="${RUN_ROOT}/rollouts" \
    trainer.default_local_dir="${RUN_ROOT}/checkpoints" \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}" \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    "${TOOL_ARGS[@]}" \
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
    actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_MODEL_LEN}" \
    actor_rollout_ref.model.enable_activation_offload=True \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=False \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.actor.fsdp_config.offload_policy="${ACTOR_OFFLOAD_POLICY}" \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype="${ACTOR_MODEL_DTYPE}" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    +ray_kwargs.ray_init.address="${RAY_ADDRESS}"
) 2>&1 | tee "${RUN_ROOT}/logs/train.log"
TRAIN_RC=${PIPESTATUS[0]}
set -e

echo "TRAIN_EXIT_CODE=${TRAIN_RC}" | tee -a "${RUN_ROOT}/logs/train.log"
echo "RUN_ROOT=${RUN_ROOT}"
echo "TRAIN_LOG=${RUN_ROOT}/logs/train.log"
echo "TENSORBOARD_DIR=${TENSORBOARD_DIR}"
echo "tensorboard --logdir '${TENSORBOARD_DIR}' --host 0.0.0.0 --port 6006"

exit "${TRAIN_RC}"
