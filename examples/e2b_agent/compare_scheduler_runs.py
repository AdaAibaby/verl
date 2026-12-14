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
"""Build the interaction scheduler A/B table from train.log files.

Usage: python compare_scheduler_runs.py static_lane=/path/a/train.log bubble_fill=/path/b/train.log [disabled=...]

V1/TQ trainer logs scheduler metrics as ``interaction_scheduler/*`` (interval since the previous step);
the legacy trainer logs them as ``timing_s/interaction_scheduler/*`` (one generate_sequences call).
"""

import json
import re
import sys

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
SCHED = "interaction_scheduler/"

# (column, candidate log keys in order of preference, how to combine steps)
COLUMNS = [
    ("gen_s", ["timing_s/gen"], "mean"),
    ("step_s", ["timing_s/step"], "mean"),
    ("rollout_wall_s", ["timing_s/agent_loop/rollout_wall_time_seconds"], "mean"),
    ("traj", [SCHED + "completed_trajectories", "timing_s/" + SCHED + "completed_trajectories"], "sum"),
    ("traj_per_s", [SCHED + "trajectory_per_second", "timing_s/" + SCHED + "trajectory_per_second"], "mean"),
    ("resident_max", [SCHED + "resident_max_observed", "timing_s/" + SCHED + "resident_max_observed"], "max"),
    ("gen_max", [SCHED + "generation_max_observed", "timing_s/" + SCHED + "generation_max_observed"], "max"),
    ("tool_max", [SCHED + "tool_max_observed", "timing_s/" + SCHED + "tool_max_observed"], "max"),
    ("gen_wait_n", [SCHED + "generation_wait_count", "timing_s/" + SCHED + "generation_wait_count"], "sum"),
    ("gen_wait_s", [SCHED + "generation_wait_seconds", "timing_s/" + SCHED + "generation_wait_seconds"], "sum"),
    ("tool_wait_n", [SCHED + "tool_wait_count", "timing_s/" + SCHED + "tool_wait_count"], "sum"),
    ("tool_wait_s", [SCHED + "tool_wait_seconds", "timing_s/" + SCHED + "tool_wait_seconds"], "sum"),
    ("fill_count", [SCHED + "fill_count", "timing_s/" + SCHED + "fill_count"], "sum"),
    ("displacement", [SCHED + "displacement_count", "timing_s/" + SCHED + "displacement_count"], "sum"),
    ("throughput", ["perf/throughput"], "mean"),
    ("score", ["critic/score/mean"], "mean"),
    ("num_turns", ["training/num_turns/mean"], "mean"),
]


def parse_log(path):
    steps, wall_time = {}, None
    with open(path, errors="replace") as handle:
        for line in handle:
            wall = re.search(rf"EXPERIMENT_WALL_TIME_SECONDS=({NUMBER})", line)
            if wall:
                wall_time = float(wall.group(1))
            match = re.search(r"(?:^|\s)step:(\d+)\s", line)
            if not match:
                continue
            row = steps.setdefault(int(match.group(1)), {})
            for name, keys, _ in COLUMNS:
                for key in keys:
                    value = re.search(rf"(?<![\w/]){re.escape(key)}:({NUMBER})", line)
                    if value:
                        row[name] = float(value.group(1))
                        break
    return steps, wall_time


def summarize(steps):
    combine = {"mean": lambda v: sum(v) / len(v), "sum": sum, "max": max}
    summary = {}
    for name, _, how in COLUMNS:
        values = [row[name] for row in steps.values() if name in row]
        summary[name] = combine[how](values) if values else None
    return summary


def fmt(value):
    return "-" if value is None else f"{value:.3f}" if abs(value) < 1000 else f"{value:.0f}"


def change(summaries, key):
    static = summaries.get("static_lane", {}).get(key)
    bubble = summaries.get("bubble_fill", {}).get(key)
    if static and bubble is not None:
        return (static - bubble) / static
    return None


def main(argv):
    runs = dict(arg.split("=", 1) for arg in argv)
    if not runs:
        raise SystemExit(__doc__)
    summaries = {}
    for policy, path in runs.items():
        steps, wall_time = parse_log(path)
        summaries[policy] = {**summarize(steps), "experiment_wall_s": wall_time, "steps": float(len(steps))}
        print(f"{policy}: {len(steps)} steps parsed from {path}")

    names = ["steps", "experiment_wall_s"] + [name for name, _, _ in COLUMNS]
    print("\n| policy | " + " | ".join(names) + " |")
    print("|" + "---|" * (len(names) + 1))
    for policy, summary in summaries.items():
        print("| " + " | ".join([policy] + [fmt(summary[name]) for name in names]) + " |")

    result = {"per_policy": summaries}
    for label, key in (
        ("gen_time_change", "gen_s"),
        ("rollout_time_change", "rollout_wall_s"),
        ("experiment_wall_time_change", "experiment_wall_s"),
    ):
        value = change(summaries, key)
        if value is not None:
            result[label] = value
            print(f"{label} = (static - bubble) / static on {key} = {value:+.2%}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
