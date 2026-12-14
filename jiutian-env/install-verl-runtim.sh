#!/usr/bin/env bash
set -euo pipefail

export PATH=/usr/local/python3.11.14/bin:$PATH
export PIP_DISABLE_PIP_VERSION_CHECK=1

PYTHON_BIN=/usr/local/python3.11.14/bin/python3
WHEEL_ROOT=/root/work/wheels
WHEELHOUSE=/root/work/wheels/verl-wheelhouse
MANIFEST="${WHEELHOUSE}/verl-runtime-packages.json"
VERL_SOURCE="${VERL_SOURCE:-/root/work/yexuemei/verl}"
BACKUP_ROOT=/root/work/yexuemei/environment-backups

echo "===== Environment ====="
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" -m pip --version
uname -m

test -f "${MANIFEST}" || {
    echo "Missing manifest: ${MANIFEST}" >&2
    exit 1
}

test -d "${VERL_SOURCE}/verl" || {
    echo "Invalid verl source directory: ${VERL_SOURCE}" >&2
    exit 1
}

mkdir -p "${BACKUP_ROOT}"

BACKUP_FILE="${BACKUP_ROOT}/before-verl-install-$(date +%Y%m%d-%H%M%S).txt"
"${PYTHON_BIN}" -m pip freeze --all > "${BACKUP_FILE}" || true
echo "Environment backup: ${BACKUP_FILE}"

echo "===== Selecting compatible wheels ====="

mapfile -d '' -t RUNTIME_WHEELS < <(
"${PYTHON_BIN}" - "${MANIFEST}" "${WHEEL_ROOT}" <<'PY'
import importlib.metadata
import json
import pathlib
import sys

from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version, InvalidVersion

manifest_path = pathlib.Path(sys.argv[1])
wheel_root = pathlib.Path(sys.argv[2])

with manifest_path.open(encoding="utf-8") as f:
    records = json.load(f)

wanted = {
    canonicalize_name(item["name"]): str(item["version"])
    for item in records
    if item["name"] != "verl"
}

# These packages belong to the Ascend image/base runtime. Do not overwrite them
# while restoring verl's Python-level dependencies.
deny = {
    "pip",
    "setuptools",
    "wheel",
    "torch",
    "torch-npu",
    "torchaudio",
    "torchvision",
    "triton-ascend",
    "vllm",
    "vllm-ascend",
    "hccl",
    "te",
    "asc-op-compile-base",
    "asc-opc-tool",
    "auto-tune",
    "ge-py",
    "llm-datadist",
    "llm-datadist-v1",
    "msobjdump",
    "mspti",
    "op-compile-tool",
    "op-gen",
    "op-test-frame",
    "opc-tool",
    "schedule-search",
    "show-kernel-debug-data",
    "superkernel",
}

# These packages must either have a compatible wheel or already exist at the
# manifest version. Abort before pip if the offline bundle is incomplete.
required = {
    "accelerate",
    "antlr4-python3-runtime",
    "bytecode",
    "codetiming",
    "datasets",
    "dill",
    "fsspec",
    "huggingface-hub",
    "hydra-core",
    "multiprocess",
    "numpy",
    "omegaconf",
    "orjson",
    "pandas",
    "peft",
    "pyarrow",
    "pybind11",
    "pylatexenc",
    "pyvers",
    "ray",
    "safetensors",
    "tensordict",
    "tokenizers",
    "torchdata",
    "transferqueue",
    "transformers",
    "wandb",
    "xgrammar",
    "xxhash",
}

supported_tags = set(sys_tags())
candidates = {}

for path in wheel_root.rglob("*.whl"):
    try:
        name, version, _build, tags = parse_wheel_filename(path.name)
    except Exception:
        continue

    name = canonicalize_name(name)

    if name in deny or name not in wanted:
        continue

    try:
        version_matches = Version(str(version)) == Version(wanted[name])
    except InvalidVersion:
        version_matches = str(version) == wanted[name]

    if not version_matches:
        continue

    if not (tags & supported_tags):
        continue

    candidates.setdefault(name, []).append(path)

missing = []

for name in sorted(required):
    if name in deny:
        continue

    if candidates.get(name):
        continue

    expected = wanted.get(name)
    try:
        installed = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        installed = None

    if expected is None or installed != expected:
        missing.append(
            f"{name}: expected={expected!r}, installed={installed!r}"
        )

if missing:
    print(
        "Offline wheel bundle is incomplete:\n  " + "\n  ".join(missing),
        file=sys.stderr,
    )
    raise SystemExit(2)

selected = []

for name in sorted(candidates):
    # Multiple wheelhouses may contain the same compatible wheel. Select one.
    paths = sorted(
        candidates[name],
        key=lambda p: (
            0 if "verl-wheelhouse" in str(p) else 1,
            len(str(p)),
            str(p),
        ),
    )
    selected.append(paths[0])

print(f"Selected {len(selected)} compatible wheels", file=sys.stderr)

for path in selected:
    sys.stdout.buffer.write(str(path).encode() + b"\0")
PY
)

if [ "${#RUNTIME_WHEELS[@]}" -eq 0 ]; then
    echo "No compatible wheels selected" >&2
    exit 1
fi

echo "Selected wheel count: ${#RUNTIME_WHEELS[@]}"

echo "===== Installing complete verl runtime ====="

"${PYTHON_BIN}" -m pip install \
    --no-index \
    --no-deps \
    --no-build-isolation \
    "${RUNTIME_WHEELS[@]}" \
    --editable "${VERL_SOURCE}"

echo "===== Import verification ====="

cd "${VERL_SOURCE}"

"${PYTHON_BIN}" - <<'PY'
import importlib
import importlib.metadata

modules = [
    "antlr4",
    "omegaconf",
    "hydra",
    "datasets",
    "pyarrow",
    "multiprocess",
    "xxhash",
    "fsspec",
    "accelerate",
    "codetiming",
    "peft",
    "torchdata",
    "wandb",
    "tensordict",
    "orjson",
    "transfer_queue",
    "transformers",
    "xgrammar",
    "ray",
    "torch",
    "torch_npu",
    "vllm",
    "vllm_ascend",
    "verl",
    "verl.trainer.main_ppo",
]

failures = []

for name in modules:
    try:
        importlib.import_module(name)
        print(f"OK      {name}")
    except Exception as exc:
        failures.append((name, type(exc).__name__, str(exc)))
        print(f"FAILED  {name}: {type(exc).__name__}: {exc}")

print("\n===== Key versions =====")

for package in [
    "verl",
    "ray",
    "torch",
    "torch-npu",
    "vllm",
    "vllm-ascend",
    "transformers",
    "datasets",
    "pyarrow",
    "tensordict",
    "TransferQueue",
]:
    try:
        print(f"{package}: {importlib.metadata.version(package)}")
    except importlib.metadata.PackageNotFoundError:
        print(f"{package}: NOT INSTALLED")
        failures.append((package, "PackageNotFoundError", "not installed"))

if failures:
    print("\nRuntime verification failed:")
    for name, kind, message in failures:
        print(f"  {name}: {kind}: {message}")
    raise SystemExit(1)

print("\nVERL_RUNTIME_READY")
PY

echo "===== Installation complete ====="
