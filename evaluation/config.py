"""The evaluation protocol: the benchmarks of paulpacaud/RoboticRewardModels-Benchmarks, how each one is scored, and
the trajectory-selection settings of the paper (see data/selection.py)."""

from __future__ import annotations

from dataclasses import dataclass

DATASET_ID = "paulpacaud/RoboticRewardModels-Benchmarks"
PROGRESS = "progress_estimation"
FAILURE_DETECTION = "failure_detection"

# trajectory selection (data/selection.py)
SEED = 42
MIN_FRAMES = 5  # reward alignment keeps trajectories with more than MIN_FRAMES frames
NUM_PER_OUTCOME = None  # policy ranking: trajectories per (task, outcome), None = all


@dataclass(frozen=True)
class Benchmark:
    kind: str  # PROGRESS or FAILURE_DETECTION (also the dataset folder)
    per_source: bool = False  # trajectories selected and metrics computed per source dataset, then averaged
    gt_curves: bool = False  # VOC against the annotated progress curves (every outcome), plus VOC* / PTA
    max_tasks: int | None = None  # ranking: cap on the number of tasks (per source)
    max_trajectories: int | None = None  # alignment: cap on the number of trajectories (per source)

    def path(self, name: str) -> str:
        return f"{self.kind}/{name}"

    @property
    def reported(self) -> tuple[str, ...]:
        if self.kind == FAILURE_DETECTION:
            return ("balanced_accuracy", "f1_balanced")
        return ("tau_a", "voc_star", "pta") if self.gt_curves else ("tau_a", "voc")


BENCHMARKS = {
    "rbm_ood": Benchmark(PROGRESS, per_source=True, max_tasks=20, max_trajectories=30),
    "manirewardbench": Benchmark(PROGRESS),
    "roboprogbench_ood": Benchmark(PROGRESS, gt_curves=True),
    "vifailback": Benchmark(FAILURE_DETECTION),
    "robofac": Benchmark(FAILURE_DETECTION),
}
