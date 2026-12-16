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
"""Pin the update-density measurement against known, synthetic change rates.

Whether delta weight sync is viable at all hangs on this number, so the
estimator has to be right before any run is read as evidence.
"""

import tempfile

import pytest
import torch

from verl.utils.update_density import UpdateDensityProbe, density_between_checkpoints, tensor_change_counts

SHAPES = [(4096, 4096), (4096, 1024), (2048, 2048), (512,)]


def make_params(shapes=SHAPES, dtype=torch.bfloat16):
    return {f"layer{i}.w": torch.randn(s, dtype=torch.float32).to(dtype) for i, s in enumerate(shapes)}


def perturb_(params, density, seed=0):
    """Move exactly `density` of each tensor's elements by one ulp."""
    g = torch.Generator().manual_seed(seed)
    for t in params.values():
        flat = t.reshape(-1)
        k = max(1, int(round(flat.numel() * density)))
        idx = torch.randperm(flat.numel(), generator=g)[:k]
        flat.view(torch.int16)[idx] += 1


def test_counts_are_exact():
    a = torch.randn(1000, 1000, dtype=torch.float32).to(torch.bfloat16)
    b = a.clone()
    b.reshape(-1).view(torch.int16)[:12345] += 1

    assert tensor_change_counts(a, b) == (12345, 1_000_000)


def test_sub_ulp_update_counts_as_unchanged():
    """The premise of delta sync: an update too small to move the stored bits
    costs nothing to send, so it must not be counted as changed."""
    a = torch.randn(512, 512, dtype=torch.float32).to(torch.bfloat16)
    b = a + torch.full_like(a, 1e-12)

    changed, total = tensor_change_counts(a, b)
    assert changed == 0
    assert total == a.numel()


def test_reshaped_tensor_counts_as_fully_changed():
    a = torch.zeros(64, 64, dtype=torch.bfloat16)
    b = torch.zeros(4096, dtype=torch.bfloat16)

    assert tensor_change_counts(a, b) == (4096, 4096)


@pytest.mark.parametrize("density", [7e-4, 1e-2, 0.1, 0.5])
def test_probe_recovers_known_density(density):
    params = make_params()
    probe = UpdateDensityProbe(sample_per_tensor=1 << 16, seed=1)
    probe.snapshot(params.items())

    perturb_(params, density, seed=int(density * 1e6))
    stats = probe.measure(params.items())

    assert stats["actor/update_density"] == pytest.approx(density, rel=0.15)
    assert stats["actor/update_density_wire_ratio"] == pytest.approx(density * 3.0, rel=0.15)


def test_probe_reports_nothing_before_first_snapshot():
    assert UpdateDensityProbe().measure(make_params([(256, 256)]).items()) == {}


def test_probe_rolls_the_baseline_forward():
    """Two measurements in a row must each describe their own step, not the
    cumulative change since the first snapshot."""
    params = make_params([(2048, 2048)])
    probe = UpdateDensityProbe(sample_per_tensor=1 << 16, seed=3)
    probe.snapshot(params.items())

    perturb_(params, 0.05, seed=11)
    first = probe.measure(params.items())
    second = probe.measure(params.items())

    assert first["actor/update_density"] == pytest.approx(0.05, rel=0.15)
    assert second["actor/update_density"] == 0.0


def test_unchanged_tensor_fraction():
    params = make_params([(2048, 2048), (2048, 2048)])
    probe = UpdateDensityProbe(sample_per_tensor=1 << 16, seed=5)
    probe.snapshot(params.items())

    only_first = {k: v for k, v in list(params.items())[:1]}
    perturb_(only_first, 0.2, seed=13)
    stats = probe.measure(params.items())

    assert stats["actor/update_density_unchanged_tensor_frac"] == pytest.approx(0.5)


class _FakeDTensor:
    """Minimal stand-in for an FSDP2 DTensor parameter.

    It exposes .to_local() and otherwise refuses the tensor operations the probe
    would perform directly, which is what the real failure looked like:
    "aten.index_select.default: got mixed torch.Tensor and DTensor". Using a
    stub keeps this a CPU test -- the original bug was invisible on plain
    tensors and only surfaced on the cluster.
    """

    def __init__(self, local: torch.Tensor):
        self._local = local
        self.dtype = local.dtype

    def to_local(self) -> torch.Tensor:
        return self._local

    @property
    def data(self):
        return self

    def reshape(self, *_args, **_kwargs):
        raise AssertionError("probe must unwrap the DTensor before reshaping it")

    def index_select(self, *_args, **_kwargs):
        raise AssertionError("probe must unwrap the DTensor before index_select")

    def numel(self) -> int:
        return self._local.numel()


def test_probe_unwraps_distributed_parameters():
    """Regression: the probe sampled DTensor parameters with a plain index
    tensor, which fails under FSDP2."""
    local = torch.randn(2048, 2048, dtype=torch.float32).to(torch.bfloat16)
    params = {"layer0.w": _FakeDTensor(local)}

    probe = UpdateDensityProbe(sample_per_tensor=1 << 16, seed=17)
    probe.snapshot(params.items())

    perturb_({"layer0.w": local}, 0.03, seed=19)
    stats = probe.measure(params.items())

    assert stats["actor/update_density"] == pytest.approx(0.03, rel=0.15)


def test_tensor_change_counts_unwraps_distributed_parameters():
    a = torch.zeros(4096, dtype=torch.bfloat16)
    b = a.clone()
    b.view(torch.int16)[:512] += 1

    assert tensor_change_counts(_FakeDTensor(a), _FakeDTensor(b)) == (512, 4096)


def test_checkpoint_diff_matches_known_density():
    with tempfile.TemporaryDirectory() as d:
        params = make_params()
        torch.save(params, f"{d}/a.pt")
        perturb_(params, 0.02, seed=7)
        torch.save(params, f"{d}/b.pt")

        stats = density_between_checkpoints(f"{d}/a.pt", f"{d}/b.pt")

    # No sampling on this path, so the tolerance is just the rounding in
    # perturb_'s per-tensor element count.
    assert stats["density"] == pytest.approx(0.02, rel=0.01)
    assert stats["unchanged_tensor_frac"] == 0.0
    assert stats["only_in_a"] == 0.0
    assert stats["only_in_b"] == 0.0
