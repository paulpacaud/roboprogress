"""Scores one benchmark from its prediction records: picks the trajectories each metric uses, then applies the
benchmark's rules (per-source average on RBM-OOD, real-robot rows only as an extra on RoboProgBench-OOD)."""

from __future__ import annotations

import numpy as np

from evaluation.config import BENCHMARKS, FAILURE_DETECTION
from evaluation.metrics.failure_detection import failure_detection
from evaluation.metrics.progress import progress_metrics


def _select(records: list[dict], ids: list[str] | None) -> list[dict]:
    if ids is None:
        return records
    by_id = {r["id"]: r for r in records}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"{len(missing)} selected trajectories have no prediction, e.g. {missing[:3]}")
    return [by_id[i] for i in ids]


def benchmark_metrics(name: str, records: list[dict], subsets: dict | None = None) -> dict:
    """Scores one benchmark. `subsets` ({"ranking": ids, "alignment": ids}, from evaluation/data/selection.py) lists the
    trajectories each metric family is computed on, as in the paper; None scores every trajectory."""
    bench = BENCHMARKS[name]
    subsets = subsets or {}
    if bench.kind == FAILURE_DETECTION:
        return failure_detection(records)
    ranking = _select(records, subsets.get("ranking"))
    alignment = _select(records, subsets.get("alignment"))
    if bench.per_source:  # averaged over the source datasets (each its own robot / lab)
        per_source = {}
        for source in sorted({r["source_dataset"] for r in ranking + alignment}):
            per_source[source] = progress_metrics([r for r in ranking if r["source_dataset"] == source],
                                                  [r for r in alignment if r["source_dataset"] == source],
                                                  bench.gt_curves)
        return {"tau_a": float(np.mean([m["tau_a"] for m in per_source.values()])),
                "voc": float(np.mean([m["voc"] for m in per_source.values()])),
                "n_ranking": len(ranking), "n_alignment": len(alignment), "per_source": per_source}
    out = progress_metrics(ranking, alignment, curve_only=bench.gt_curves)
    if bench.gt_curves:  # RoboProgBench-OOD: also on its real-robot rows only
        out["real_only"] = progress_metrics([r for r in ranking if r["subset"] == "real"],
                                            [r for r in alignment if r["subset"] == "real"], curve_only=True)
    return out
