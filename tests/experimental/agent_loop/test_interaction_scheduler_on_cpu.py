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
import asyncio
import time
import unittest

from verl.experimental.agent_loop.interaction_scheduler import (
    METRIC_PREFIX,
    InteractionScheduler,
    merge_scheduler_metrics,
)

GEN_S = 0.02
TOOL_S = 0.05


async def _trajectory(scheduler, turns, log=None, name=None):
    async with scheduler.trajectory_scope():
        if log is not None:
            log.append(("start", name, time.monotonic()))
        for _ in range(turns):
            async with scheduler.generation_scope():
                await asyncio.sleep(GEN_S)
            async with scheduler.tool_scope():
                await asyncio.sleep(TOOL_S)
        if log is not None:
            log.append(("end", name, time.monotonic()))


def _metric(scheduler, key):
    return scheduler.get_metrics()[METRIC_PREFIX + key]


def _assert_all_slots_free(test, scheduler):
    test.assertEqual(scheduler._resident_sem._value, scheduler.max_resident_trajectories)
    test.assertEqual(scheduler._generation_sem._value, scheduler.max_generation_concurrency)
    test.assertEqual(scheduler._tool_sem._value, scheduler.max_tool_concurrency)
    test.assertEqual((scheduler._resident, scheduler._generating, scheduler._in_tool), (0, 0, 0))


class TestInteractionScheduler(unittest.IsolatedAsyncioTestCase):
    async def test_static_lane_holds_generation_slot_across_tool_wait(self):
        s = InteractionScheduler(
            "static_lane", max_resident_trajectories=8, max_generation_concurrency=2, max_tool_concurrency=8
        )
        await asyncio.gather(*[_trajectory(s, turns=3) for _ in range(6)])

        # Trajectories queued for a lane are resident too.
        self.assertEqual(_metric(s, "resident_max_observed"), 6)
        self.assertEqual(_metric(s, "generation_max_observed"), 2)
        self.assertEqual(_metric(s, "fill_count"), 0)
        self.assertEqual(_metric(s, "displacement_count"), 0)
        self.assertGreater(_metric(s, "generation_wait_count"), 0)
        self.assertEqual(_metric(s, "completed_trajectories"), 6)
        _assert_all_slots_free(self, s)

    async def test_static_lane_is_not_a_batch_barrier(self):
        s = InteractionScheduler(
            "static_lane", max_resident_trajectories=8, max_generation_concurrency=2, max_tool_concurrency=8
        )
        log = []
        await asyncio.gather(
            _trajectory(s, turns=1, log=log, name="short"),
            _trajectory(s, turns=6, log=log, name="long"),
            _trajectory(s, turns=1, log=log, name="queued"),
        )
        t = {(kind, name): ts for kind, name, ts in log}
        self.assertGreaterEqual(t[("start", "queued")], t[("end", "short")])
        self.assertLess(t[("start", "queued")], t[("end", "long")])

    async def test_bubble_fill_releases_generation_slot_during_tool(self):
        s = InteractionScheduler(
            "bubble_fill", max_resident_trajectories=8, max_generation_concurrency=2, max_tool_concurrency=8
        )
        await asyncio.gather(*[_trajectory(s, turns=3) for _ in range(6)])

        self.assertEqual(_metric(s, "resident_max_observed"), 6)
        self.assertLessEqual(_metric(s, "generation_max_observed"), 2)
        self.assertGreater(_metric(s, "fill_count"), 0)
        self.assertGreater(_metric(s, "displacement_count"), 0)
        self.assertLessEqual(_metric(s, "displacement_count"), _metric(s, "fill_count"))
        _assert_all_slots_free(self, s)

    async def test_bubble_fill_counts_fill_without_displacement(self):
        # One generation overlapping one tool wait is a fill even when lanes are far from full.
        s = InteractionScheduler(
            "bubble_fill", max_resident_trajectories=8, max_generation_concurrency=8, max_tool_concurrency=8
        )
        await asyncio.gather(*[_trajectory(s, turns=3) for _ in range(2)])
        self.assertGreater(_metric(s, "fill_count"), 0)
        self.assertEqual(_metric(s, "displacement_count"), 0)

    async def test_interval_trajectory_metrics(self):
        s = InteractionScheduler(
            "bubble_fill", max_resident_trajectories=4, max_generation_concurrency=2, max_tool_concurrency=4
        )
        await asyncio.gather(*[_trajectory(s, turns=1) for _ in range(4)])
        await asyncio.sleep(0.3)
        metrics = s.get_metrics(reset=True)
        self.assertEqual(metrics[METRIC_PREFIX + "completed_trajectories"], 4)
        # The window ends at the last trajectory exit, not at the read.
        self.assertGreater(metrics[METRIC_PREFIX + "active_window_seconds"], GEN_S + TOOL_S)
        self.assertLess(metrics[METRIC_PREFIX + "active_window_seconds"], 0.25)

        async def fail():
            async with s.trajectory_scope():
                raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            await fail()
        self.assertEqual(_metric(s, "completed_trajectories"), 0)

        # A trajectory still resident at the read stays in the next window.
        holder = asyncio.create_task(_trajectory(s, turns=1))
        await asyncio.sleep(0.01)
        s.get_metrics(reset=True)
        await holder
        metrics = s.get_metrics(reset=True)
        self.assertEqual(metrics[METRIC_PREFIX + "completed_trajectories"], 1)
        self.assertGreater(metrics[METRIC_PREFIX + "active_window_seconds"], 0)

    async def test_bubble_fill_respects_resident_limit(self):
        s = InteractionScheduler(
            "bubble_fill", max_resident_trajectories=3, max_generation_concurrency=2, max_tool_concurrency=8
        )
        await asyncio.gather(*[_trajectory(s, turns=2) for _ in range(6)])
        self.assertEqual(_metric(s, "resident_max_observed"), 3)

    async def test_tool_concurrency_limit(self):
        s = InteractionScheduler(
            "bubble_fill", max_resident_trajectories=4, max_generation_concurrency=4, max_tool_concurrency=1
        )
        await asyncio.gather(*[_trajectory(s, turns=2) for _ in range(4)])
        self.assertEqual(_metric(s, "tool_max_observed"), 1)
        self.assertGreater(_metric(s, "tool_wait_count"), 0)
        self.assertGreater(_metric(s, "tool_wait_seconds"), 0)

    async def test_disabled_imposes_no_limits(self):
        s = InteractionScheduler(
            "disabled", max_resident_trajectories=1, max_generation_concurrency=1, max_tool_concurrency=1
        )
        await asyncio.gather(*[_trajectory(s, turns=2) for _ in range(5)])
        self.assertEqual(_metric(s, "policy"), 0)
        self.assertEqual(_metric(s, "resident_max_observed"), 5)
        self.assertEqual(_metric(s, "generation_max_observed"), 5)
        self.assertEqual(_metric(s, "tool_max_observed"), 5)
        self.assertEqual(_metric(s, "generation_wait_count"), 0)
        self.assertEqual(_metric(s, "tool_wait_count"), 0)
        self.assertEqual(_metric(s, "fill_count"), 0)

    async def test_cancel_and_exception_release_slots(self):
        for policy in ("static_lane", "bubble_fill"):
            s = InteractionScheduler(
                policy, max_resident_trajectories=2, max_generation_concurrency=1, max_tool_concurrency=1
            )

            async def hold_in_tool(s=s):
                async with s.trajectory_scope():
                    async with s.generation_scope():
                        await asyncio.sleep(0)
                    async with s.tool_scope():
                        await asyncio.sleep(10)

            holder = asyncio.create_task(hold_in_tool())
            await asyncio.sleep(0.01)
            # Blocked on the generation slot (static_lane) or the tool slot (bubble_fill).
            waiter = asyncio.create_task(hold_in_tool())
            await asyncio.sleep(0.01)
            waiter.cancel()
            holder.cancel()
            await asyncio.gather(holder, waiter, return_exceptions=True)
            _assert_all_slots_free(self, s)

            async def fail_in_generation(s=s):
                async with s.trajectory_scope():
                    async with s.generation_scope():
                        raise RuntimeError("boom")

            with self.assertRaises(RuntimeError):
                await fail_in_generation()
            _assert_all_slots_free(self, s)

            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(hold_in_tool(), timeout=0.01)
            _assert_all_slots_free(self, s)

            await asyncio.wait_for(_trajectory(s, turns=1), timeout=1.0)

    async def test_get_metrics_reset(self):
        s = InteractionScheduler(
            "bubble_fill", max_resident_trajectories=2, max_generation_concurrency=1, max_tool_concurrency=1
        )
        await asyncio.gather(*[_trajectory(s, turns=1) for _ in range(2)])
        first = s.get_metrics(reset=True)
        self.assertEqual(first[METRIC_PREFIX + "policy"], 2)
        self.assertEqual(first[METRIC_PREFIX + "resident_max_observed"], 2)
        second = s.get_metrics()
        self.assertEqual(second[METRIC_PREFIX + "resident_max_observed"], 0)
        self.assertEqual(second[METRIC_PREFIX + "generation_wait_count"], 0)


class TestMergeAndConfig(unittest.TestCase):
    def test_merge_scheduler_metrics(self):
        a = InteractionScheduler("bubble_fill").get_metrics()
        b = dict(a)
        a.update(
            {
                METRIC_PREFIX + "generation_max_observed": 3.0,
                METRIC_PREFIX + "fill_count": 4.0,
                METRIC_PREFIX + "completed_trajectories": 6.0,
                METRIC_PREFIX + "active_window_seconds": 2.0,
            }
        )
        b.update(
            {
                METRIC_PREFIX + "generation_max_observed": 5.0,
                METRIC_PREFIX + "fill_count": 1.0,
                METRIC_PREFIX + "completed_trajectories": 2.0,
                METRIC_PREFIX + "active_window_seconds": 4.0,
            }
        )
        merged = merge_scheduler_metrics([a, b])
        self.assertEqual(merged[METRIC_PREFIX + "policy"], 2.0)
        self.assertEqual(merged[METRIC_PREFIX + "generation_max_observed"], 5.0)
        self.assertEqual(merged[METRIC_PREFIX + "fill_count"], 5.0)
        self.assertEqual(merged[METRIC_PREFIX + "completed_trajectories"], 8.0)
        self.assertEqual(merged[METRIC_PREFIX + "active_window_seconds"], 4.0)
        self.assertEqual(merged[METRIC_PREFIX + "trajectory_per_second"], 2.0)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            InteractionScheduler("round_robin")

    def test_config_validation(self):
        from verl.workers.config import InteractionSchedulerConfig

        self.assertEqual(InteractionSchedulerConfig().policy, "disabled")
        for kwargs in (
            {"policy": "round_robin"},
            {"max_resident_trajectories": 0},
            {"max_tool_concurrency": -1},
            {"max_generation_concurrency": True},
            {"max_resident_trajectories": 4, "max_generation_concurrency": 8},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                InteractionSchedulerConfig(**kwargs)
        cfg = InteractionSchedulerConfig(
            policy="bubble_fill", max_resident_trajectories=16, max_generation_concurrency=4, max_tool_concurrency=2
        )
        self.assertEqual(InteractionScheduler.from_config(cfg).max_generation_concurrency, 4)


if __name__ == "__main__":
    unittest.main()
