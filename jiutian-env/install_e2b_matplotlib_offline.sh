#!/usr/bin/env bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/usr/local/python3.11.14/bin/python3}"
E2B_WHEELHOUSE="${E2B_WHEELHOUSE:-/root/work/wheels/e2b-2.50.0-cp311-aarch64}"
MATPLOTLIB_WHEELHOUSE="${MATPLOTLIB_WHEELHOUSE:-/root/work/wheels/matplotlib-cp311-aarch64}"
TENSORBOARD_WHEELHOUSE="${TENSORBOARD_WHEELHOUSE:-/root/work/wheels/tensorboard-cp311-aarch64}"

export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
export PIP_DISABLE_PIP_VERSION_CHECK=1

echo "===== Offline package installation ====="
echo "Python: ${PYTHON_BIN}"
echo "E2B wheelhouse: ${E2B_WHEELHOUSE}"
echo "Matplotlib wheelhouse: ${MATPLOTLIB_WHEELHOUSE}"
echo "TensorBoard wheelhouse: ${TENSORBOARD_WHEELHOUSE}"

if [ ! -x "${PYTHON_BIN}" ]; then
  echo "Python interpreter not found or not executable: ${PYTHON_BIN}" >&2
  exit 1
fi

if [ ! -d "${E2B_WHEELHOUSE}" ]; then
  echo "E2B wheel directory not found: ${E2B_WHEELHOUSE}" >&2
  exit 1
fi

if [ ! -d "${MATPLOTLIB_WHEELHOUSE}" ]; then
  echo "Matplotlib wheel directory not found: ${MATPLOTLIB_WHEELHOUSE}" >&2
  exit 1
fi

if [ ! -d "${TENSORBOARD_WHEELHOUSE}" ]; then
  echo "TensorBoard wheel directory not found: ${TENSORBOARD_WHEELHOUSE}" >&2
  exit 1
fi

"${PYTHON_BIN}" - <<'PY'
import platform
import sys

print("Python version:", sys.version.replace("\n", " "))
print("Architecture:", platform.machine())

if sys.version_info[:2] != (3, 11):
    raise SystemExit(
        f"Python 3.11 is required by this wheel bundle; got {sys.version_info.major}.{sys.version_info.minor}"
    )
PY

echo "===== Installing E2B 2.50.0, Matplotlib 3.10.3, and TensorBoard ====="

"${PYTHON_BIN}" -m pip install \
  --no-index \
  --find-links="${E2B_WHEELHOUSE}" \
  --find-links="${MATPLOTLIB_WHEELHOUSE}" \
  --find-links="${TENSORBOARD_WHEELHOUSE}" \
  'e2b==2.50.0' \
  'matplotlib==3.10.3' \
  'tensorboard'

echo "===== Installed packages ====="

"${PYTHON_BIN}" - <<'PY'
import importlib.metadata

for package in ("e2b", "matplotlib", "tensorboard"):
    distribution = importlib.metadata.distribution(package)
    print(f"{package}=={distribution.version}")
    print(f"  location: {distribution.locate_file('')}")

from torch.utils.tensorboard import SummaryWriter

print(f"SummaryWriter import: {SummaryWriter.__module__}.{SummaryWriter.__name__}")
print("E2B_MATPLOTLIB_TENSORBOARD_READY")
PY

echo "===== Installation complete ====="
