#!/usr/bin/env bash
set -euo pipefail

unset RAY_ADDRESS

export PATH=/usr/local/python3.11.14/bin:${PATH}

export RAY_USAGE_STATS_ENABLED=0
export RAY_USAGE_STATS_PROMPT_ENABLED=0
export PYTHONUNBUFFERED=1

export VERL_PLATFORM=huawei
export DEVICE=npu
export VERL_USE_UV=0

export E2B_API_URL=https://dev-e2b.xiaobei.top
export E2B_DOMAIN=dev-e2b.xiaobei.top
export E2B_PROXY=http://10.202.9.50:3928
export E2B_API_KEY=e2b_4291fc7c3dabdebbd3c0d12151d4e3762a55

ray stop --force || true

cd /root/work

setsid -f /usr/local/python3.11.14/bin/python3 \
  /root/work/raystart.py \
  > "/root/work/raystart-${RANK:-unknown}.launcher.log" 2>&1

echo "Ray launcher submitted, RANK=${RANK:-unset}"
echo "Log: /root/work/raystart-${RANK:-unknown}.launcher.log"