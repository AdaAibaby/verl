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
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export VERL_LOGGING_LEVEL=INFO
export MPLBACKEND=Agg

export E2B_API_URL="${E2B_API_URL:-https://dev-e2b.xiaobei.top}"
export E2B_DOMAIN="${E2B_DOMAIN:-dev-e2b.xiaobei.top}"
export E2B_PROXY="${E2B_PROXY:-http://10.202.9.50:3928}"
export E2B_API_KEY=e2b_4291fc7c3dabdebbd3c0d12151d4e3762a55
: "${E2B_API_KEY:?请先通过九天 Secret 或 export E2B_API_KEY=... 设置密钥}"

MODEL_PATH=/root/work/models/Qwen3-8B
TRAIN_FILE=/root/work/yexuemei/data/e2b-agent-gsm8k-full/train-full-fixed.parquet
VAL_FILE=/root/work/yexuemei/data/e2b-agent-gsm8k-full/test-full-fixed.parquet
TOOL_CONFIG=/root/work/yexuemei/verl/examples/e2b_agent/tool_config.yaml

TARGET_STEPS="${TARGET_STEPS:-2}"
VALIDATION_FREQ="${VALIDATION_FREQ:--1}"
SAVE_FREQ="${SAVE_FREQ:--1}"
AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-30}"
TRAIN_NNODES="${TRAIN_NNODES:-2}"
NPU_PER_NODE="${NPU_PER_NODE:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"
CLUSTER_RANK="${RANK:-0}"
RAYSTART_SCRIPT="${RAYSTART_SCRIPT:-/root/work/raystart.py}"
RAY_HEAD_ADDRESS="${RAY_HEAD_ADDRESS:-127.0.0.1:6379}"
RAY_CLUSTER_TIMEOUT="${RAY_CLUSTER_TIMEOUT:-900}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/root/work/yexuemei/experiments}"
AUTO_RUN_ID_SCRIPT="${AUTO_RUN_ID_SCRIPT:-${EXPERIMENT_ROOT}/auto_run_id.py}"
RUN_ID_PREFIX="${RUN_ID_PREFIX:-e2b8b}"

if [ "${TRAIN_NNODES}" -gt 1 ]; then
  : "${RANK:?多机启动时平台必须为每个节点设置 RANK，主节点为 0}"

  if [ -z "${RUN_ID:-}" ]; then
    test -f "${AUTO_RUN_ID_SCRIPT}"
    RUN_ID="$("${PYTHON_BIN}" "${AUTO_RUN_ID_SCRIPT}" "${RUN_ID_PREFIX}")"
  fi
else
  RUN_ID="${RUN_ID:-${RUN_ID_PREFIX}-$(date +%Y%m%d-%H%M%S)}"
fi

export RUN_ID
echo "Resolved RUN_ID=${RUN_ID}"

RUN_ROOT="${EXPERIMENT_ROOT}/e2b-gspo-8b-${TARGET_STEPS}steps-${RUN_ID}"
TENSORBOARD_DIR="${RUN_ROOT}/tensorboard"
CLUSTER_RESULT_FILE="${RUN_ROOT}/cluster-result.env"
export RUN_ROOT TARGET_STEPS TENSORBOARD_DIR TRAIN_NNODES NPU_PER_NODE
export TRAIN_BATCH_SIZE PPO_MINI_BATCH_SIZE RAY_CLUSTER_TIMEOUT

bash /root/work/yexuemei/verl/jiutian-env/install-verl-runtim.sh
bash /root/work/yexuemei/verl/jiutian-env/install_e2b_matplotlib_offline.sh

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
  echo "RUN_ID=${RUN_ID} 已经存在完成状态，请更换 RUN_ID：${CLUSTER_RESULT_FILE}" >&2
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
echo "RAYSTART_SCRIPT=${RAYSTART_SCRIPT}"
test -f "${RAYSTART_SCRIPT}"

RAYSTART_LOG="${RUN_ROOT}/logs/raystart-${CLUSTER_RANK}.launcher.log"
echo "RAYSTART_LOG=${RAYSTART_LOG}"
setsid -f "${PYTHON_BIN}" "${RAYSTART_SCRIPT}" > "${RAYSTART_LOG}" 2>&1

if [ "${CLUSTER_RANK}" != "0" ]; then
  echo "Worker rank ${CLUSTER_RANK} 已启动 Ray，等待主节点训练结果：${CLUSTER_RESULT_FILE}"
  while [ ! -f "${CLUSTER_RESULT_FILE}" ]; do
    sleep 5
  done
  # shellcheck disable=SC1090
  source "${CLUSTER_RESULT_FILE}"
  echo "Worker rank ${CLUSTER_RANK} observed training exit=${CLUSTER_EXIT_CODE}"
  exit "${CLUSTER_EXIT_CODE}"
fi

export RAY_ADDRESS="${RAY_HEAD_ADDRESS}"

echo "===== Wait for Ray cluster ====="
"${PYTHON_BIN}" - <<'PY' 2>&1 | tee "${RUN_ROOT}/logs/ray-cluster-check.log"
import os
import time

import ray

address = os.environ["RAY_ADDRESS"]
expected_nodes = int(os.environ["TRAIN_NNODES"])
npu_per_node = float(os.environ["NPU_PER_NODE"])
timeout = float(os.environ.get("RAY_CLUSTER_TIMEOUT", "900"))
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

echo "===== Configuration ====="
cat <<EOF
RUN_ROOT=${RUN_ROOT}
EXPERIMENT_ROOT=${EXPERIMENT_ROOT}
MODEL_PATH=${MODEL_PATH}
TRAIN_FILE=${TRAIN_FILE}
VAL_FILE=${VAL_FILE}
TOOL_CONFIG=${TOOL_CONFIG}
TARGET_STEPS=${TARGET_STEPS}
VALIDATION_FREQ=${VALIDATION_FREQ}
SAVE_FREQ=${SAVE_FREQ}
AGENT_NUM_WORKERS=${AGENT_NUM_WORKERS}
TRAIN_NNODES=${TRAIN_NNODES}
NPU_PER_NODE=${NPU_PER_NODE}
RAY_ADDRESS=${RAY_ADDRESS}
TENSORBOARD_DIR=${TENSORBOARD_DIR}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE}
ROLLOUT_N=2
EOF

echo "===== NPU status ====="
npu-smi info

echo "===== Input files ====="
ls -lh \
  "${MODEL_PATH}/config.json" \
  "${TRAIN_FILE}" \
  "${VAL_FILE}" \
  "${TOOL_CONFIG}"

echo "===== E2B preflight ====="
"${PYTHON_BIN}" -m verl.experimental.agent_loop.tools.e2b_preflight \
  --tool-config "${TOOL_CONFIG}" \
  2>&1 | tee "${RUN_ROOT}/logs/e2b-preflight.log"

echo "===== Start ${TARGET_STEPS}-step Agentic RL training ====="
set +e
set -o pipefail
(
  NNODES="${TRAIN_NNODES}" \
  NDEVICES_PER_NODE="${NPU_PER_NODE}" \
  MODEL_PATH="${MODEL_PATH}" \
  TRAIN_FILE="${TRAIN_FILE}" \
  TEST_FILE="${VAL_FILE}" \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
  PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE}" \
  ROLLOUT_N=2 \
  SP_SIZE=2 \
  ROLLOUT_TP=2 \
  ROLLOUT_GPU_MEM_UTIL=0.40 \
  MAX_PROMPT_LENGTH=2048 \
  MAX_RESPONSE_LENGTH=1536 \
  PPO_MAX_TOKEN_LEN_PER_GPU=3072 \
  TOTAL_EPOCHS=1 \
  SAVE_FREQ="${SAVE_FREQ}" \
  TEST_FREQ="${VALIDATION_FREQ}" \
  PROJECT_NAME=E2B-GSPO-QWEN3-8B \
  EXPERIMENT_NAME=Qwen3-8B-E2B-${TARGET_STEPS}Steps \
  bash examples/gspo_trainer/run_qwen3_8b_fsdp.sh \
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
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=2 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.agent.num_workers="${AGENT_NUM_WORKERS}" \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.40 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
    +ray_kwargs.ray_init.address="${RAY_ADDRESS}"
) 2>&1 | tee "${RUN_ROOT}/logs/train.log"
TRAIN_RC=${PIPESTATUS[0]}
set -e

echo "TRAIN_EXIT_CODE=${TRAIN_RC}" | tee -a "${RUN_ROOT}/logs/train.log"

echo "===== Collect E2B lifecycle logs ====="
LIFECYCLE_LOG="${RUN_ROOT}/logs/e2b-lifecycle.log"
: > "${LIFECYCLE_LOG}"
grep -aE \
  'sandbox created backend=e2b|sandbox execute tool_call_id=|sandbox closed backend=e2b|E2B create failed|E2B execute failed|sandbox close failed' \
  "${RUN_ROOT}/logs/train.log" > "${LIFECYCLE_LOG}" || true

echo "===== Parse lifecycle, tool calls, and training metrics ====="
"${PYTHON_BIN}" - <<'PY'
import csv
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

root = Path(os.environ["RUN_ROOT"])
metrics_dir = root / "metrics"

# E2B lifecycle log: authoritative for create/close when available.
log_path = root / "logs" / "e2b-lifecycle.log"
log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
log_lines = log_text.splitlines()
log_exit_codes = Counter(re.findall(r"exit_code=(None|-?\d+)", log_text))
log_stats = {
    "create_success": sum("sandbox created backend=e2b" in line for line in log_lines),
    "create_failure": sum("E2B create failed" in line for line in log_lines),
    "execute_returned": sum("sandbox execute tool_call_id=" in line for line in log_lines),
    "execute_failure": sum("E2B execute failed" in line for line in log_lines),
    "execute_exit_0": log_exit_codes.get("0", 0),
    "execute_exit_nonzero": sum(v for k, v in log_exit_codes.items() if k not in {"0", "None"}),
    "execute_exit_none": log_exit_codes.get("None", 0),
    "timeout_count": sum(re.search(r"timed_out=(True|1)", line) is not None for line in log_lines),
    "close_success": sum(
        "sandbox closed backend=e2b" in line and re.search(r"success=(1|True)", line) is not None
        for line in log_lines
    ),
    "close_failure": sum(
        "sandbox close failed" in line
        or ("sandbox closed backend=e2b" in line and re.search(r"success=(0|False)", line) is not None)
        for line in log_lines
    ),
}

# Rollout JSONL: reliable source for tool calls and responses.
rollout_stats = {
    "files": 0,
    "trajectories": 0,
    "trajectories_with_tool_calls": 0,
    "tool_calls": 0,
    "tool_responses": 0,
    "malformed_json_lines": 0,
}
rollout_exit_codes = Counter()
rollout_timeouts = 0

for path in sorted((root / "rollouts").glob("*.jsonl")):
    rollout_stats["files"] += 1
    with path.open(errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                rollout_stats["malformed_json_lines"] += 1
                continue
            output = str(row.get("output", ""))
            calls = output.count("<tool_call>")
            responses = output.count("<tool_response>")
            rollout_stats["trajectories"] += 1
            rollout_stats["tool_calls"] += calls
            rollout_stats["tool_responses"] += responses
            rollout_stats["trajectories_with_tool_calls"] += int(calls > 0)
            rollout_exit_codes.update(re.findall(r"\[exit_code\]\s*(None|-?\d+)", output))
            rollout_timeouts += len(re.findall(r"\[status\].*?timed out", output, re.IGNORECASE))

rollout_stats["unanswered_tool_calls"] = max(
    rollout_stats["tool_calls"] - rollout_stats["tool_responses"], 0
)
rollout_stats["execute_exit_0"] = rollout_exit_codes.get("0", 0)
rollout_stats["execute_exit_nonzero"] = sum(
    v for k, v in rollout_exit_codes.items() if k not in {"0", "None"}
)
rollout_stats["execute_exit_none"] = rollout_exit_codes.get("None", 0)
rollout_stats["timeout_count"] = rollout_timeouts
rollout_stats["tool_call_trajectory_rate"] = (
    rollout_stats["trajectories_with_tool_calls"] / rollout_stats["trajectories"]
    if rollout_stats["trajectories"] else None
)

# max(), not addition: one execution may appear in both sources.
summary = {
    "create_success": max(log_stats["create_success"], rollout_stats["tool_responses"]),
    "create_failure": log_stats["create_failure"],
    "execute_returned": max(log_stats["execute_returned"], rollout_stats["tool_responses"]),
    "execute_failure": log_stats["execute_failure"],
    "execute_exit_0": max(log_stats["execute_exit_0"], rollout_stats["execute_exit_0"]),
    "execute_exit_nonzero": max(log_stats["execute_exit_nonzero"], rollout_stats["execute_exit_nonzero"]),
    "execute_exit_none": max(log_stats["execute_exit_none"], rollout_stats["execute_exit_none"]),
    "timeout_count": max(log_stats["timeout_count"], rollout_stats["timeout_count"]),
    "close_success": log_stats["close_success"],
    "close_failure": log_stats["close_failure"],
    "close_status_observed": log_stats["close_success"] + log_stats["close_failure"] > 0,
    "tool_calls": rollout_stats["tool_calls"],
    "tool_responses": rollout_stats["tool_responses"],
    "unanswered_tool_calls": rollout_stats["unanswered_tool_calls"],
    "trajectories": rollout_stats["trajectories"],
    "trajectories_with_tool_calls": rollout_stats["trajectories_with_tool_calls"],
    "tool_call_trajectory_rate": rollout_stats["tool_call_trajectory_rate"],
    "create_success_inferred_from_rollouts": max(
        rollout_stats["tool_responses"] - log_stats["create_success"], 0
    ),
    "execute_returned_inferred_from_rollouts": max(
        rollout_stats["tool_responses"] - log_stats["execute_returned"], 0
    ),
    "lifecycle_log": log_stats,
    "rollout_evidence": rollout_stats,
}
create_total = summary["create_success"] + summary["create_failure"]
execute_total = summary["execute_returned"] + summary["execute_failure"]
summary["create_success_rate"] = summary["create_success"] / create_total if create_total else None
summary["execute_success_rate"] = summary["execute_exit_0"] / execute_total if execute_total else None
summary["close_completion_rate"] = (
    summary["close_success"] / summary["create_success"]
    if summary["create_success"] and summary["close_status_observed"] else None
)
(metrics_dir / "e2b-lifecycle-summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
)

env_values = {
    "E2B_CREATE_SUCCESS": summary["create_success"],
    "E2B_CREATE_FAILURE": summary["create_failure"],
    "E2B_EXECUTE_RETURNED": summary["execute_returned"],
    "E2B_EXECUTE_FAILURE": summary["execute_failure"],
    "E2B_EXECUTE_EXIT_0": summary["execute_exit_0"],
    "E2B_EXECUTE_EXIT_NONZERO": summary["execute_exit_nonzero"],
    "E2B_EXECUTE_EXIT_NONE": summary["execute_exit_none"],
    "E2B_TIMEOUT_COUNT": summary["timeout_count"],
    "E2B_CLOSE_SUCCESS": summary["close_success"],
    "E2B_CLOSE_FAILURE": summary["close_failure"],
    "E2B_CLOSE_STATUS_OBSERVED": int(summary["close_status_observed"]),
    "E2B_TOOL_CALLS": summary["tool_calls"],
    "E2B_TOOL_RESPONSES": summary["tool_responses"],
    "E2B_UNANSWERED_TOOL_CALLS": summary["unanswered_tool_calls"],
    "E2B_TRAJECTORIES": summary["trajectories"],
    "E2B_TRAJECTORIES_WITH_TOOL_CALLS": summary["trajectories_with_tool_calls"],
}
(metrics_dir / "e2b-lifecycle-summary.env").write_text(
    "".join(f"{key}={value}\n" for key, value in env_values.items())
)
print(json.dumps(summary, indent=2, ensure_ascii=False))

# Parse training metrics.
train_text = (root / "logs" / "train.log").read_text(errors="replace")
number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
wanted = [
    "actor/loss", "actor/pg_loss", "actor/grad_norm", "actor/entropy",
    "critic/score/mean", "critic/rewards/mean", "critic/advantages/mean",
    "response_length/mean", "training/num_turns/mean", "timing_s/gen",
    "timing_s/update_actor", "timing_s/step", "perf/throughput", "perf/mfu/actor",
]
rows = {}
for line in train_text.splitlines():
    match = re.search(r"(?:^|\s)step:(\d+)", line) or re.search(r"training/global_step:(\d+)", line)
    if not match:
        continue
    step = int(match.group(1))
    row = rows.setdefault(step, {"step": step})
    for key in wanted:
        value = re.search(re.escape(key) + rf":({number})", line)
        if value:
            row[key] = float(value.group(1))
    for value in re.finditer(
        rf"([A-Za-z0-9_./@-]*val[A-Za-z0-9_./@-]*(?:acc|reward)/mean@1):({number})", line
    ):
        row[value.group(1)] = float(value.group(2))

ordered = [rows[step] for step in sorted(rows)]
columns = ["step"]
for row in ordered:
    for key in row:
        if key not in columns:
            columns.append(key)
with (metrics_dir / "training-metrics.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=columns)
    writer.writeheader()
    writer.writerows(ordered)

grad_values = [row["actor/grad_norm"] for row in ordered if "actor/grad_norm" in row]
training_summary = {
    "max_completed_step": max(rows) if rows else 0,
    "max_grad_norm": max(grad_values) if grad_values else None,
    "nonzero_gradient_observed": bool(grad_values and max(grad_values) > 0),
}
(metrics_dir / "training-summary.json").write_text(
    json.dumps(training_summary, indent=2, ensure_ascii=False) + "\n"
)
(metrics_dir / "training-summary.env").write_text(
    f"MAX_COMPLETED_STEP={training_summary['max_completed_step']}\n"
    f"NONZERO_GRADIENT_OBSERVED={int(training_summary['nonzero_gradient_observed'])}\n"
)
print(json.dumps(training_summary, indent=2, ensure_ascii=False))

# Plot is optional; missing matplotlib must not fail the run.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as exc:
    print(f"Metrics saved, but plot skipped: {exc}")
else:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    groups = [
        (["actor/loss", "actor/pg_loss", "actor/grad_norm"], "Actor training"),
        (["critic/score/mean", "critic/rewards/mean", "critic/advantages/mean"], "Reward"),
        ([k for k in columns if "val" in k], "Validation"),
        (["perf/throughput", "timing_s/step", "timing_s/gen"], "Performance"),
    ]
    for axis, (keys, title) in zip(axes.flat, groups, strict=True):
        for key in keys:
            points = [(row["step"], row[key]) for row in ordered if key in row and math.isfinite(row[key])]
            if points:
                axis.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=key)
        axis.set_title(title)
        axis.set_xlabel("step")
        axis.grid(True, alpha=0.3)
        if axis.lines:
            axis.legend()
    fig.tight_layout()
    fig.savefig(root / "plots" / "training-curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
PY

echo "===== Generated files ====="
find "${RUN_ROOT}/validation" -type f -name '*.jsonl' -ls || true
find "${RUN_ROOT}/rollouts" -type f -name '*.jsonl' -ls || true
find "${RUN_ROOT}/checkpoints" -maxdepth 1 -type d -name 'global_step_*' -print | sort -V || true

source "${RUN_ROOT}/metrics/training-summary.env"
source "${RUN_ROOT}/metrics/e2b-lifecycle-summary.env"

FINAL_STATUS=0
if [ "${TRAIN_RC}" -ne 0 ]; then
  echo "FAILED: training process exit=${TRAIN_RC}"
  FINAL_STATUS=1
fi
if [ "${MAX_COMPLETED_STEP}" -lt "${TARGET_STEPS}" ]; then
  echo "FAILED: only completed step ${MAX_COMPLETED_STEP}/${TARGET_STEPS}"
  FINAL_STATUS=1
fi
if [ "${NONZERO_GRADIENT_OBSERVED}" -ne 1 ]; then
  echo "FAILED: no non-zero actor gradient was observed"
  FINAL_STATUS=1
fi
if [ "${E2B_TOOL_CALLS}" -le 0 ]; then
  echo "FAILED: no model tool call was recorded in rollout JSONL"
  FINAL_STATUS=1
fi
if [ "${E2B_TOOL_RESPONSES}" -le 0 ]; then
  echo "FAILED: no tool response was recorded in rollout JSONL"
  FINAL_STATUS=1
fi
if [ "${E2B_EXECUTE_EXIT_0}" -le 0 ]; then
  echo "FAILED: no successful E2B command execution was recorded"
  FINAL_STATUS=1
fi
if [ "${E2B_UNANSWERED_TOOL_CALLS}" -gt 0 ]; then
  echo "WARNING: unanswered tool calls=${E2B_UNANSWERED_TOOL_CALLS}"
fi
if [ "${E2B_CREATE_FAILURE}" -gt 0 ]; then
  echo "WARNING: E2B create failures=${E2B_CREATE_FAILURE}"
fi
if [ "${E2B_EXECUTE_FAILURE}" -gt 0 ]; then
  echo "WARNING: E2B execute failures=${E2B_EXECUTE_FAILURE}"
fi
if [ "${E2B_CLOSE_FAILURE}" -gt 0 ]; then
  echo "WARNING: E2B close failures=${E2B_CLOSE_FAILURE}"
fi
if [ "${E2B_CLOSE_STATUS_OBSERVED}" -ne 1 ]; then
  echo "WARNING: sandbox close status was not observed in the training log"
fi

echo "===== Final result ====="
echo "TRAIN_EXIT_CODE=${TRAIN_RC}"
echo "MAX_COMPLETED_STEP=${MAX_COMPLETED_STEP}"
echo "NONZERO_GRADIENT_OBSERVED=${NONZERO_GRADIENT_OBSERVED}"
echo "E2B_TOOL_CALLS=${E2B_TOOL_CALLS}"
echo "E2B_TOOL_RESPONSES=${E2B_TOOL_RESPONSES}"
echo "E2B_UNANSWERED_TOOL_CALLS=${E2B_UNANSWERED_TOOL_CALLS}"
echo "E2B_TRAJECTORIES=${E2B_TRAJECTORIES}"
echo "E2B_TRAJECTORIES_WITH_TOOL_CALLS=${E2B_TRAJECTORIES_WITH_TOOL_CALLS}"
echo "E2B_CREATE_SUCCESS=${E2B_CREATE_SUCCESS}"
echo "E2B_CREATE_FAILURE=${E2B_CREATE_FAILURE}"
echo "E2B_EXECUTE_RETURNED=${E2B_EXECUTE_RETURNED}"
echo "E2B_EXECUTE_EXIT_0=${E2B_EXECUTE_EXIT_0}"
echo "E2B_EXECUTE_EXIT_NONZERO=${E2B_EXECUTE_EXIT_NONZERO}"
echo "E2B_EXECUTE_EXIT_NONE=${E2B_EXECUTE_EXIT_NONE}"
echo "E2B_EXECUTE_FAILURE=${E2B_EXECUTE_FAILURE}"
echo "E2B_TIMEOUT_COUNT=${E2B_TIMEOUT_COUNT}"
echo "E2B_CLOSE_SUCCESS=${E2B_CLOSE_SUCCESS}"
echo "E2B_CLOSE_FAILURE=${E2B_CLOSE_FAILURE}"
echo "E2B_CLOSE_STATUS_OBSERVED=${E2B_CLOSE_STATUS_OBSERVED}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "RAY_ADDRESS=${RAY_ADDRESS}"
echo "Metrics:"
echo "  ${RUN_ROOT}/metrics/training-metrics.csv"
echo "  ${RUN_ROOT}/metrics/training-summary.json"
echo "  ${RUN_ROOT}/metrics/e2b-lifecycle-summary.json"
echo "Plot:"
echo "  ${RUN_ROOT}/plots/training-curves.png"
echo "TensorBoard:"
echo "  ${TENSORBOARD_DIR}"
echo "  tensorboard --logdir '${TENSORBOARD_DIR}' --host 0.0.0.0 --port 6006"

if [ "${FINAL_STATUS}" -eq 0 ]; then
  echo "AGENTIC_E2B_TRAINING_SUCCESS"
else
  echo "AGENTIC_E2B_TRAINING_FAILED"
fi
exit "${FINAL_STATUS}"
