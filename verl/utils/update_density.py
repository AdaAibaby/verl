#!/usr/bin/env python3
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Measure how many parameter elements an update actually changes.

Delta weight sync only pays off when an update leaves most elements bit-identical
in their storage dtype. The wire saving is essentially a function of that
density alone: one changed element costs its value plus an index (6 bytes for
bf16 + int32) against 2 bytes if everything is sent, so

    wire / full ~= density * 3

Measured on this stack, Qwen3-0.6B (dense) and Qwen3-30B-A3B (MoE) both come out
at 0.00209 for an assumed density of 7e-4 -- identical, 50x apart in size, one
dense and one sparse. The ratio is therefore not the open question; the density
is, and it was assumed rather than measured.

Two ways to get it, both provided here:

* ``UpdateDensityProbe`` -- online, around a single optimizer step. Cheap enough
  to leave on: it keeps a fixed random sample of each tensor rather than a full
  copy. Note this is the density of ONE optimizer step. A training step runs
  several mini-batch updates before the next weight sync, and successive updates
  may touch different elements, so the per-sync density is at least this value.
  It is still decisive in one direction: if the per-step figure is already large,
  the per-sync figure cannot be small and delta sync is not viable.

* ``density_between_checkpoints`` -- exact, between two saved checkpoints. This
  is the per-sync figure when the checkpoints are one sync apart. Needs the
  checkpoints on disk, hence the separate entry point rather than a hot path.

Density is measured on the stored bit pattern, not on a tolerance: an update
smaller than the dtype's resolution is exactly what delta sync gets to skip.
"""

import argparse
import os
from typing import Any, Iterable, Optional

import torch

__all__ = ["UpdateDensityProbe", "density_between_checkpoints", "tensor_change_counts"]

# Elements sampled per tensor. 2^16 keeps the probe's own memory negligible
# (128 KiB per tensor at 2 bytes) while bounding the relative error of a
# per-tensor density estimate to a few percent down to roughly 1e-3.
DEFAULT_SAMPLE_PER_TENSOR = 1 << 16

# Tensors smaller than this are compared whole; sampling them buys nothing.
SMALL_TENSOR_ELEMS = 1 << 18


def _bit_view(t: torch.Tensor) -> torch.Tensor:
    """Reinterpret a tensor as same-width integers so comparison is exact.

    Comparing values would hide the thing being measured: an update that moves a
    weight by less than one ulp leaves the stored bits untouched, and those are
    precisely the elements delta sync does not have to send.
    """
    width = t.element_size()
    as_int = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}.get(width)
    if as_int is None:
        return t
    return t.contiguous().view(as_int)


def _local_shard(t: torch.Tensor) -> torch.Tensor:
    """Return the rank-local data behind a possibly distributed parameter.

    Under FSDP2 a parameter is a DTensor, and mixing it with a plain index
    tensor raises "got mixed torch.Tensor and DTensor". The local shard is also
    the scope we want: verl's delta sender diffs its own shard too, so each rank
    reports the density of the slice it would have to transmit.
    """
    to_local = getattr(t, "to_local", None)
    if callable(to_local):
        return to_local()
    return t


def tensor_change_counts(before: torch.Tensor, after: torch.Tensor) -> tuple[int, int]:
    """Return (changed, total) over the stored bit patterns of two tensors."""
    if _local_shard(before).shape != _local_shard(after).shape or before.dtype != after.dtype:
        # A reshaped or re-typed tensor counts as fully changed: delta sync
        # cannot express it as an index/value list against the old copy.
        return after.numel(), after.numel()

    a = _bit_view(_local_shard(before).reshape(-1))
    b = _bit_view(_local_shard(after).reshape(-1))

    return int((a != b).sum().item()), a.numel()


class UpdateDensityProbe:
    """Sample-based density of a single optimizer step.

    Usage: ``snapshot()`` before the step, ``measure()` after. Both take the
    module's named parameters. Returns an empty dict until a snapshot exists, so
    the first step of a run reports nothing rather than a wrong number.
    """

    def __init__(
        self,
        sample_per_tensor: int = DEFAULT_SAMPLE_PER_TENSOR,
        seed: int = 0,
        max_tensors: Optional[int] = None,
    ):
        self.sample_per_tensor = sample_per_tensor
        self.seed = seed
        self.max_tensors = max_tensors
        self._index: dict[str, Optional[torch.Tensor]] = {}
        self._before: dict[str, torch.Tensor] = {}

    def _sample_index(self, name: str, numel: int, device) -> Optional[torch.Tensor]:
        """Fixed per-tensor index set, so the same elements are compared each step."""
        if numel <= SMALL_TENSOR_ELEMS:
            return None
        if name not in self._index:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(hash((self.seed, name)) & 0x7FFFFFFF)
            idx = torch.randperm(numel, generator=gen)[: self.sample_per_tensor]
            self._index[name] = idx.sort().values
        return self._index[name].to(device)

    def _gather(self, named_params: Iterable[tuple[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for i, (name, param) in enumerate(named_params):
            if self.max_tensors is not None and i >= self.max_tensors:
                break
            data = _local_shard(param.data)
            # An empty local shard means this rank holds none of this parameter.
            if data.numel() == 0:
                continue
            flat = data.reshape(-1)
            idx = self._sample_index(name, flat.numel(), flat.device)
            picked = flat if idx is None else flat.index_select(0, idx)
            out[name] = _bit_view(picked).detach().clone()
        return out

    def snapshot(self, named_params: Iterable[tuple[str, torch.Tensor]]) -> None:
        self._before = self._gather(named_params)

    def measure(self, named_params: Iterable[tuple[str, torch.Tensor]]) -> dict[str, float]:
        if not self._before:
            return {}

        after = self._gather(named_params)

        changed = 0
        total = 0
        per_tensor_max = 0.0
        unchanged_tensors = 0
        counted_tensors = 0
        for name, a in self._before.items():
            b = after.get(name)
            if b is None or b.shape != a.shape:
                continue
            c = int((a != b).sum().item())
            n = a.numel()
            changed += c
            total += n
            counted_tensors += 1
            if c == 0:
                unchanged_tensors += 1
            per_tensor_max = max(per_tensor_max, c / n)

        self._before = after
        if total == 0:
            return {}

        density = changed / total
        return {
            "actor/update_density": density,
            # Wire/full for an (index,value) encoding of the sampled change set.
            # Compare against 1.0, which is what full sync costs.
            "actor/update_density_wire_ratio": density * 3.0,
            "actor/update_density_max_tensor": per_tensor_max,
            "actor/update_density_unchanged_tensor_frac": unchanged_tensors / counted_tensors,
            "actor/update_density_sampled_elems": float(total),
        }


def _iter_state_dict(path: str) -> dict[str, torch.Tensor]:
    """Load a checkpoint directory or file into a flat name -> tensor mapping."""
    if os.path.isdir(path):
        try:
            from safetensors.torch import load_file
        except ImportError as exc:  # pragma: no cover - depends on deployment
            raise RuntimeError("safetensors is required to read a checkpoint directory") from exc

        merged: dict[str, torch.Tensor] = {}
        shards = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
        if not shards:
            raise FileNotFoundError(f"no .safetensors shards under {path}")
        for shard in shards:
            merged.update(load_file(os.path.join(path, shard), device="cpu"))
        return merged

    obj: Any = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model", "module"):
        if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
            obj = obj[key]
            break
    return {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}


def density_between_checkpoints(path_a: str, path_b: str, verbose: bool = False) -> dict[str, float]:
    """Exact density between two checkpoints, over every shared tensor.

    When the two are one weight sync apart this is the figure delta sync is
    actually governed by, with no sampling and no per-mini-batch undercount.
    """
    a = _iter_state_dict(path_a)
    b = _iter_state_dict(path_b)

    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("the two checkpoints share no tensor names")

    changed = 0
    total = 0
    unchanged_tensors = 0
    worst = ("", 0.0)
    for name in shared:
        c, n = tensor_change_counts(a[name], b[name])
        changed += c
        total += n
        if c == 0:
            unchanged_tensors += 1
        if n and c / n > worst[1]:
            worst = (name, c / n)
        if verbose:
            print(f"{name:70} {c:>12}/{n:<12} {c / n if n else 0:.6f}")

    density = changed / total
    return {
        "density": density,
        "wire_ratio": density * 3.0,
        "changed_elems": float(changed),
        "total_elems": float(total),
        "tensors": float(len(shared)),
        "unchanged_tensor_frac": unchanged_tensors / len(shared),
        "max_tensor_density": worst[1],
        "max_tensor_name": worst[0],
        "only_in_a": float(len(set(a) - set(b))),
        "only_in_b": float(len(set(b) - set(a))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exact parameter-update density between two checkpoints "
        "(see verl/utils/update_density.py for why this matters for delta sync)."
    )
    parser.add_argument("checkpoint_a", help="earlier checkpoint (directory of .safetensors, or a torch file)")
    parser.add_argument("checkpoint_b", help="later checkpoint")
    parser.add_argument("--verbose", action="store_true", help="print per-tensor counts")
    args = parser.parse_args()

    stats = density_between_checkpoints(args.checkpoint_a, args.checkpoint_b, verbose=args.verbose)
    width = max(len(k) for k in stats)
    for key, value in stats.items():
        if isinstance(value, str):
            print(f"{key:<{width}}  {value}")
        elif float(value).is_integer() and key.endswith(("elems", "tensors", "only_in_a", "only_in_b")):
            print(f"{key:<{width}}  {int(value)}")
        else:
            print(f"{key:<{width}}  {value:.6f}")


if __name__ == "__main__":
    main()
