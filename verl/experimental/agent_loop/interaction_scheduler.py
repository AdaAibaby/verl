# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Per-AgentLoopWorker scheduling of trajectories, LLM generation and tool calls.

Policies:
- ``disabled``: no limits. Counters still run so the implicit overlap of the async agent loop is measurable.
- ``static_lane``: a trajectory holds one generation slot from start to finish, tool waits included. A finished
  trajectory frees its slot immediately for the next queued one; there is no batch barrier.
- ``bubble_fill``: a generation slot is held only around each ``generate()`` call, so a trajectory waiting on
  a tool lets another trajectory generate.

One instance must be shared by all trajectories of a worker; per-trajectory instances would not limit anything.
"""

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Policy ids are exported as a float metric so the active policy shows up on the same dashboard as the counters.
POLICY_IDS = {"disabled": 0, "static_lane": 1, "bubble_fill": 2}
METRIC_PREFIX = "interaction_scheduler/"


class InteractionScheduler:
    """Shared concurrency gate for one AgentLoopWorker.

    Three bounded semaphores guard resident trajectories, concurrent generations and concurrent tool
    calls. Metrics are interval scoped, so each training step reports its own window.
    """
    def __init__(
        self,
        policy: str = "disabled",
        max_resident_trajectories: int = 32,
        max_generation_concurrency: int = 8,
        max_tool_concurrency: int = 1,
    ):
        if policy not in POLICY_IDS:
            raise ValueError(f"Unknown interaction scheduler policy {policy!r}; expected one of {list(POLICY_IDS)}")
        self.policy = policy
        self.max_resident_trajectories = max_resident_trajectories
        self.max_generation_concurrency = max_generation_concurrency
        self.max_tool_concurrency = max_tool_concurrency

        self._resident_sem = asyncio.BoundedSemaphore(max_resident_trajectories)
        self._generation_sem = asyncio.BoundedSemaphore(max_generation_concurrency)
        self._tool_sem = asyncio.BoundedSemaphore(max_tool_concurrency)

        self._resident = 0
        self._generating = 0
        # Tool calls in progress, including ones still waiting for a tool slot.
        self._in_tool = 0
        self._tool_running = 0
        self._reset_metrics()

        logger.info(
            "interaction scheduler policy=%s max_resident_trajectories=%d max_generation_concurrency=%d "
            "max_tool_concurrency=%d",
            policy,
            max_resident_trajectories,
            max_generation_concurrency,
            max_tool_concurrency,
        )

    @classmethod
    def from_config(cls, config: Any) -> "InteractionScheduler":
        return cls(
            policy=config.policy,
            max_resident_trajectories=config.max_resident_trajectories,
            max_generation_concurrency=config.max_generation_concurrency,
            max_tool_concurrency=config.max_tool_concurrency,
        )

    @property
    def enabled(self) -> bool:
        return self.policy != "disabled"

    def _reset_metrics(self) -> None:
        """Start a new measurement interval. Peaks seed from current occupancy rather than from zero."""
        self._metrics = {
            "resident_max_observed": self._resident,
            "generation_max_observed": self._generating,
            "tool_max_observed": self._tool_running,
            "generation_wait_count": 0,
            "generation_wait_seconds": 0.0,
            "tool_wait_count": 0,
            "tool_wait_seconds": 0.0,
            "fill_count": 0,
            "displacement_count": 0,
            "completed_trajectories": 0,
        }
        # Active window: first trajectory entry (or the reset, if trajectories are still resident) up to the
        # last trajectory exit (or the read, if trajectories are still resident).
        self._window_start = time.monotonic() if self._resident else None
        self._window_end = None

    def _observe(self, key: str, value: int) -> None:
        """Track the running maximum of a gauge."""
        if value > self._metrics[key]:
            self._metrics[key] = value

    async def _acquire(self, sem: asyncio.Semaphore, kind: str) -> None:
        """Acquire a semaphore and record the wait only when the caller actually blocked."""
        must_wait = sem.locked()
        start = time.monotonic()
        await sem.acquire()
        if must_wait:
            self._metrics[f"{kind}_wait_count"] += 1
            self._metrics[f"{kind}_wait_seconds"] += time.monotonic() - start

    async def enter_trajectory(self) -> None:
        """Admit a trajectory. Under static_lane it also takes the generation slot it holds for life."""
        if self.enabled:
            await self._resident_sem.acquire()
        # A static_lane trajectory queued for its lane is already resident.
        self._resident += 1
        self._observe("resident_max_observed", self._resident)
        if self._window_start is None:
            self._window_start = time.monotonic()
        if self.policy == "static_lane":
            try:
                await self._acquire(self._generation_sem, "generation")
            except BaseException:
                    # Roll residency back if the lane acquire is cancelled, otherwise the permit leaks.
                self._resident -= 1
                self._resident_sem.release()
                raise

    def exit_trajectory(self) -> None:
        """Release everything the trajectory holds and close the active window at this instant."""
        if self.policy == "static_lane":
            self._generation_sem.release()
        self._resident -= 1
        if self.enabled:
            self._resident_sem.release()
        self._window_end = time.monotonic()

    @asynccontextmanager
    async def trajectory_scope(self):
        """Context manager form of enter/exit. Counts the trajectory as completed only on a clean exit."""
        await self.enter_trajectory()
        try:
            yield
            self._metrics["completed_trajectories"] += 1
        finally:
            self.exit_trajectory()

    @asynccontextmanager
    async def generation_scope(self):
        """Wrap only the actual ``server_manager.generate()`` call."""
        if self.policy == "bubble_fill":
            await self._acquire(self._generation_sem, "generation")
        self._generating += 1
        try:
            self._observe("generation_max_observed", self._generating)
            if self.policy == "bubble_fill" and self._in_tool:
                # fill: this generation overlaps another trajectory's tool wait.
                # displacement: it would not fit if tool waiters still held their lanes as in static_lane.
                # _in_tool counts tool calls, which equals trajectories when max_parallel_calls=1.
                self._metrics["fill_count"] += 1
                if self._generating + self._in_tool > self.max_generation_concurrency:
                    self._metrics["displacement_count"] += 1
            yield
        finally:
            self._generating -= 1
            if self.policy == "bubble_fill":
                self._generation_sem.release()

    @asynccontextmanager
    async def tool_scope(self):
        """Wrap one tool call (create -> execute -> release). Never releases a generation slot."""
        self._in_tool += 1
        try:
            if self.enabled:
                await self._acquire(self._tool_sem, "tool")
            self._tool_running += 1
            try:
                self._observe("tool_max_observed", self._tool_running)
                yield
            finally:
                self._tool_running -= 1
                if self.enabled:
                    self._tool_sem.release()
        finally:
            self._in_tool -= 1

    def _active_window_seconds(self) -> float:
        if self._window_start is None:
            return 0.0
        # While trajectories are still resident the window has no end yet, so measure up to now.
        end = time.monotonic() if self._resident or self._window_end is None else self._window_end
        return max(end - self._window_start, 0.0)

    def get_metrics(self, reset: bool = False) -> dict[str, float]:
        """Interval metrics since the previous ``reset=True`` read (or since construction)."""
        values = {**self._metrics, "active_window_seconds": self._active_window_seconds()}
        metrics = {METRIC_PREFIX + "policy": float(POLICY_IDS[self.policy])}
        metrics.update({METRIC_PREFIX + k: float(v) for k, v in values.items()})
        if reset:
            logger.info(
                "interaction scheduler policy=%s %s",
                self.policy,
                " ".join(f"{k}={v:g}" for k, v in values.items()),
            )
            self._reset_metrics()
        return metrics


def merge_scheduler_metrics(per_worker: list[dict[str, float]]) -> dict[str, float]:
    """Combine worker metrics: peaks and window length take the max, counts and wait seconds are summed.

    Also adds ``trajectory_per_second`` = completed trajectories / longest worker active window.
    """
    merged: dict[str, float] = {}
    for metrics in per_worker:
        for key, value in metrics.items():
            if key not in merged:
                merged[key] = value
            elif key.endswith("_max_observed") or key == METRIC_PREFIX + "active_window_seconds":
                merged[key] = max(merged[key], value)
            elif key != METRIC_PREFIX + "policy":
                merged[key] += value
    if merged:
        window = merged[METRIC_PREFIX + "active_window_seconds"]
        completed = merged[METRIC_PREFIX + "completed_trajectories"]
        merged[METRIC_PREFIX + "trajectory_per_second"] = completed / window if window > 0 else 0.0
    return merged
