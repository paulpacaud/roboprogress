"""Which trajectories each metric scores: the trajectory selection of the paper evaluation.

The selection follows 1) the original papers' protocols, and 2) inherent metrics constraints:
1) RBM-OOD's original protocol involves a cap on the tasks and trajectories, so we reproduce the original protocol here.
2)  Policy ranking (Kendall tau-a) uses the tasks that have several outcomes; reward alignment (VOC) uses the successful
trajectories. The subsets are drawn with a fixed seed, in the dataset's row order, so they are the same on every run:

    ranking   - drop the tasks without a successful trajectory; keep the tasks with more than one outcome; when
                MAX_TASKS caps them, shuffle the sorted task list and keep the first MAX_TASKS; keep every
                trajectory of the kept tasks.
    alignment - keep the successful trajectories (every outcome on RoboProgBench-OOD, whose failures carry a progress
                curve) with more than MIN_FRAMES frames; when MAX_TRAJECTORIES caps them, draw that many.
"""

from __future__ import annotations

from collections import defaultdict
from random import Random

from evaluation.config import BENCHMARKS, MIN_FRAMES, NUM_PER_OUTCOME, PROGRESS, SEED

SUCCESS = "successful"
SELECTION_COLUMNS = ("id", "task", "outcome", "source_dataset", "num_frames")


def _ranking(rows: list[dict], max_tasks: int | None) -> list[str]:
    tasks_with_success = {r["task"] for r in rows if r["outcome"] == SUCCESS}
    rows = [r for r in rows if r["task"] in tasks_with_success]
    by_task = defaultdict(lambda: defaultdict(list))
    for k, r in enumerate(rows):
        by_task[r["task"]][r["outcome"]].append(k)
    tasks = sorted((task, outcomes) for task, outcomes in by_task.items() if len(outcomes) > 1)
    rng = Random(SEED)
    if max_tasks is not None:
        rng.shuffle(tasks)
        tasks = tasks[:max_tasks]
    ids = []
    for _, outcomes in sorted(tasks):
        for outcome in sorted(outcomes):
            indices = sorted(outcomes[outcome])
            num = len(indices) if NUM_PER_OUTCOME is None else min(NUM_PER_OUTCOME, len(indices))
            ids += [rows[k]["id"] for k in rng.sample(indices, num)]
    return ids


def _alignment(rows: list[dict], max_trajectories: int | None, outcomes: set[str] | None) -> list[str]:
    rows = [r for r in rows if r["num_frames"] > MIN_FRAMES and (outcomes is None or r["outcome"] in outcomes)]
    tasks_with_success = {r["task"] for r in rows if r["outcome"] == SUCCESS}
    rows = [r for r in rows if r["task"] in tasks_with_success]
    ids = [r["id"] for r in rows]
    if max_trajectories is not None and max_trajectories < len(ids):
        ids = Random(SEED).sample(ids, max_trajectories)
    return ids


def select(name: str, rows: list[dict]) -> dict[str, list[str]] | None:
    """{"ranking": ids, "alignment": ids} for a progress benchmark, from its rows in dataset order (dicts with id,
    task, outcome, source_dataset, num_frames); None for the benchmarks scored on every trajectory."""
    bench = BENCHMARKS[name]
    if bench.kind != PROGRESS:
        return None
    outcomes = None if bench.gt_curves else {SUCCESS}  # failures with a GT curve are scored too
    groups = defaultdict(list)
    for r in rows:
        groups[r["source_dataset"] if bench.per_source else None].append(r)
    out = {"ranking": [], "alignment": []}
    for group in groups.values():
        out["ranking"] += _ranking(group, bench.max_tasks)
        out["alignment"] += _alignment(group, bench.max_trajectories, outcomes)
    return out
