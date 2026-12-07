#!/usr/bin/env bash
set -euo pipefail

cd /root/work/yexuemei/verl

export PATH=/usr/local/python3.11.14/bin:${PATH}

RAY_CLUSTER_ADDRESS="${RAY_CLUSTER_ADDRESS:-127.0.0.1:6379}"

echo "===== Ray cluster status ====="

if ! ray status --address="${RAY_CLUSTER_ADDRESS}"; then
    echo "ERROR: 无法连接 Ray 集群：${RAY_CLUSTER_ADDRESS}" >&2
    echo "请检查 /root/work/raystart-${RANK:-0}.launcher.log" >&2
    exit 1
fi

echo
echo "===== Ray node environment and NPU memory ====="

RAY_CLUSTER_ADDRESS="${RAY_CLUSTER_ADDRESS}" python3 - <<'PY'
import os
import shutil
import subprocess

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


address = os.environ["RAY_CLUSTER_ADDRESS"]
ray.init(address=address)


@ray.remote(num_cpus=0.01)
def check_node():
    result = {
        "node_ip": ray.util.get_node_ip_address(),
        "hostname": os.uname().nodename,
        "E2B_API_KEY": bool(os.environ.get("E2B_API_KEY")),
        "E2B_API_URL": os.environ.get("E2B_API_URL"),
        "E2B_DOMAIN": os.environ.get("E2B_DOMAIN"),
        "E2B_PROXY": os.environ.get("E2B_PROXY"),
        "ASCEND_RT_VISIBLE_DEVICES": os.environ.get(
            "ASCEND_RT_VISIBLE_DEVICES"
        ),
        "NPU_VISIBLE_DEVICES": os.environ.get("NPU_VISIBLE_DEVICES"),
    }

    npu_smi = shutil.which("npu-smi")

    if npu_smi is None:
        result["npu_smi_ok"] = False
        result["npu_smi_output"] = "npu-smi command not found"
        return result

    try:
        completed = subprocess.run(
            [npu_smi, "info"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
            check=False,
        )
        result["npu_smi_ok"] = completed.returncode == 0
        result["npu_smi_returncode"] = completed.returncode
        result["npu_smi_output"] = completed.stdout.strip()
    except Exception as exc:
        result["npu_smi_ok"] = False
        result["npu_smi_output"] = f"{type(exc).__name__}: {exc}"

    return result


alive_nodes = [node for node in ray.nodes() if node.get("Alive")]

print(f"Alive Ray nodes: {len(alive_nodes)}")

refs = []

for node in alive_nodes:
    refs.append(
        check_node.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=node["NodeID"],
                soft=False,
            )
        ).remote()
    )

results = ray.get(refs)
failed = False

for result in sorted(results, key=lambda item: item["node_ip"]):
    print()
    print("=" * 80)
    print(
        f"Node: {result['hostname']} "
        f"IP: {result['node_ip']}"
    )
    print("-" * 80)

    print("E2B_API_KEY set:", result["E2B_API_KEY"])
    print("E2B_API_URL:", result["E2B_API_URL"])
    print("E2B_DOMAIN:", result["E2B_DOMAIN"])
    print("E2B_PROXY:", result["E2B_PROXY"])
    print(
        "ASCEND_RT_VISIBLE_DEVICES:",
        result["ASCEND_RT_VISIBLE_DEVICES"],
    )
    print(
        "NPU_VISIBLE_DEVICES:",
        result["NPU_VISIBLE_DEVICES"],
    )

    missing = [
        name
        for name in (
            "E2B_API_KEY",
            "E2B_API_URL",
            "E2B_DOMAIN",
            "E2B_PROXY",
        )
        if not result.get(name)
    ]

    if missing:
        failed = True
        print(
            "ERROR: 缺少 E2B 环境变量："
            + ", ".join(missing)
        )

    print()
    print("----- npu-smi info -----")
    print(result["npu_smi_output"])

    if not result["npu_smi_ok"]:
        failed = True
        print("ERROR: npu-smi 检查失败")


ray.shutdown()

if failed:
    raise SystemExit(
        "节点检查失败，请检查上述 E2B 环境或 NPU 状态"
    )

print()
print("All Ray nodes passed E2B and NPU checks.")
PY

echo
echo "===== Ray, E2B and NPU checks passed ====="