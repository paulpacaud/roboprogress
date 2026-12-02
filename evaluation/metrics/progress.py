"""Progress metrics from per-trajectory prediction records: tau_a (outcome ranking), VOC, and on annotated progress
curves VOC+ / VOC- / VOC* and PTA.

Records are the dicts written by run_eval.py: `task`, `outcome`, `progress` [8], `target` [8], `num_used` (real frames
before padding), `has_curve`.
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr

QUALITY_RANK = {"failure": 1, "suboptimal": 2, "successful": 3}
GT_EPS = 1e-4  # a GT step is flat when |delta| <= GT_EPS
CHUNK_DELTA_TOL = 0.02  # a GT chunk = consecutive steps of one direction whose size stays within this of the mean


def kendall_tau_a(x, y) -> float:
    """Kendall's tau-a (ties count in the denominator)."""
    concordant = discordant = 0
    n = len(x)
    for i, j in itertools.combinations(range(n), 2):
        dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
        if dx == 0 or dy == 0:
            continue
        if dx == dy:
            concordant += 1
        else:
            discordant += 1
    return (concordant - discordant) / (n * (n - 1) / 2)


def tau_a_last(records: list[dict]) -> float:
    """Outcome ranking: per task, Kendall's tau-a between the outcome rank and the last-frame progress over every
    combination of one trajectory per outcome present (>= 2 outcomes), averaged per task, then over tasks."""
    by_task = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_task[r["task"]][r["outcome"]].append(float(r["progress"][-1]))
    task_scores = []
    for outcomes in by_task.values():
        present = [q for q in ("failure", "suboptimal", "successful") if outcomes[q]]
        if len(present) < 2:
            continue
        gold = [QUALITY_RANK[q] for q in present]
        scores = [kendall_tau_a(gold, list(combo)) for combo in itertools.product(*(outcomes[q] for q in present))]
        task_scores.append(float(np.mean(scores)) if scores else 0.0)
    return float(np.mean(task_scores)) if task_scores else float("nan")


def voc(records: list[dict]) -> float:
    """Value-order correlation: per trajectory, Pearson correlation between predicted progress and the target over the
    8 frames (0 when undefined), averaged over the scored trajectories."""
    values = []
    for r in records:
        target, progress = np.asarray(r["target"], float), np.asarray(r["progress"], float)
        if np.ptp(target) == 0 or np.ptp(progress) == 0:  # constant input: correlation undefined
            values.append(0.0)
            continue
        corr = pearsonr(target, progress).statistic
        values.append(0.0 if np.isnan(corr) else float(corr))
    return float(np.mean(values)) if values else float("nan")


def _directions(targets: np.ndarray) -> list[str]:
    return ["up" if d > GT_EPS else "down" if d < -GT_EPS else "flat" for d in np.diff(targets)]


def _chunks(targets: np.ndarray) -> list[tuple[str, int, int]]:
    """(direction, first frame, last frame) of every linear piece of a GT curve."""
    deltas, directions, spans, start = np.diff(targets), _directions(targets), [], 0
    while start < len(deltas):
        end = start
        while (end + 1 < len(deltas) and directions[end + 1] == directions[start]
               and abs(deltas[end + 1] - deltas[start : end + 1].mean()) <= CHUNK_DELTA_TOL):
            end += 1
        spans.append((directions[start], start, end + 1))
        start = end + 1
    return spans


def _chunk_voc(values: np.ndarray) -> float:
    """Pearson correlation between the predicted progress over one GT chunk and time (sign of the step for 2 frames,
    0 for a flat prediction)."""
    if np.ptp(values) == 0:
        return 0.0
    if len(values) == 2:
        return float(np.sign(values[1] - values[0]))
    return float(pearsonr(np.arange(len(values)), values).statistic)


def _curve(record: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """(predicted, GT) progress over the real frames (padding dropped) of a trajectory with a GT curve, else None."""
    n = record["num_used"]
    if not record["has_curve"] or n < 2:
        return None
    return np.asarray(record["progress"], np.float64)[:n], np.asarray(record["target"], np.float64)[:n]


def _chunk_vocs(pred: np.ndarray, target: np.ndarray, direction: str) -> list[float]:
    """Chunk VOC of every GT chunk of one direction."""
    return [_chunk_voc(pred[a : b + 1]) for d, a, b in _chunks(target) if d == direction]


def _sign_agreement(pred: np.ndarray, target: np.ndarray, direction: str) -> tuple[int, int]:
    """(GT steps of `direction` whose predicted step goes the same way, GT steps of `direction`)."""
    gt = np.asarray(_directions(target))
    steps = np.diff(pred)
    predicted = np.where(steps > 0, "up", np.where(steps < 0, "down", "flat"))
    return int(((gt == direction) & (predicted == direction)).sum()), int((gt == direction).sum())


def gt_curve_metrics(records: list[dict]) -> dict[str, float]:
    """On trajectories with a GT progress curve (padding frames dropped):
    VOC+ = chunk VOC on rising GT chunks (mean per trajectory, then over trajectories), VOC- = the same on falling
    chunks (pooled over all chunks), VOC* = (VOC+ - VOC-) / 2; PTA = (Recall+ + Recall-) / 2 where Recall+/- = share of
    GT rising / falling transitions whose predicted step has the same sign (pooled over trajectories)."""
    curves = [c for c in map(_curve, records) if c is not None]
    up_traj = [float(np.mean(ups)) for ups in (_chunk_vocs(p, t, "up") for p, t in curves) if ups]
    down_chunks = [v for p, t in curves for v in _chunk_vocs(p, t, "down")]
    out = {"num_curve_trajectories": len(curves)}
    if up_traj and down_chunks:
        out["voc_up"] = float(np.mean(up_traj))
        out["voc_down"] = float(np.mean(down_chunks))
        out["voc_star"] = (out["voc_up"] - out["voc_down"]) / 2
    recall = {}
    for d in ("up", "down"):
        agreement = [_sign_agreement(p, t, d) for p, t in curves]
        hits, total = sum(h for h, _ in agreement), sum(n for _, n in agreement)
        recall[d] = hits / total if total else None
    if recall["up"] is not None and recall["down"] is not None:
        out["recall_up"], out["recall_down"] = recall["up"], recall["down"]
        out["pta"] = (out["recall_up"] + out["recall_down"]) / 2
    return out


def progress_metrics(ranking: list[dict], alignment: list[dict], curve_only: bool) -> dict[str, float]:
    """tau_a on the ranking trajectories; VOC on the successful alignment trajectories vs time, or (curve_only) on the
    alignment trajectories with a GT curve vs that curve, plus VOC* / PTA."""
    scored = [r for r in alignment if r["has_curve"]] if curve_only else [r for r in alignment if r["outcome"] == "successful"]
    out = {"tau_a": tau_a_last(ranking), "voc": voc(scored), "n_ranking": len(ranking), "n_alignment": len(alignment)}
    if curve_only:
        out.update(gt_curve_metrics(alignment))
    return out
