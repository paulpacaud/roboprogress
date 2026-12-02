"""Evaluate RoboProgress on the benchmarks of paulpacaud/RoboticRewardModels-Benchmarks.

    python -m evaluation.run_eval --benchmarks all --out results/
    python -m evaluation.run_eval --benchmarks robofac --num_shards 4 --shard_id 0 --out results/   # one GPU per shard
    python -m evaluation.run_eval --benchmarks all --metrics_only --out results/                      # merge shards

Run from the repository root.

Each metric is computed on the trajectories the paper scored, selected from the dataset by evaluation/data/selection.py
(e.g. RBM-OOD ranks policies on 20 tasks per source); --all_trajectories scores every trajectory instead.
Predictions go to <out>/<benchmark>/predictions_<shard>.jsonl (finished trajectories are skipped on restart), the
metrics to <out>/metrics.json.
"""

from __future__ import annotations

import argparse
import json
import os

from datasets import Dataset

from evaluation.config import BENCHMARKS, DATASET_ID
from evaluation.data.dataset import keep_ids, load_benchmark, metric_subsets
from evaluation.data.predictions import META_COLUMNS, prediction_record, read_predictions, saved_ids
from evaluation.metrics.scoring import benchmark_metrics
from roboprogress import RoboProgress
from roboprogress.config import BASE_MODEL_ID, DEFAULT_MODEL_ID


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", default="all", help=f"comma-separated, or all: {', '.join(BENCHMARKS)}")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID, help="hub id or local folder")
    ap.add_argument("--base_model", default=BASE_MODEL_ID, help="processor source (hub id or folder)")
    ap.add_argument("--dataset", default=DATASET_ID, help="hub id or local copy of the dataset repo")
    ap.add_argument("--out", default="results")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None,
                    help="first N trajectories only, scored on all of them (smoke test)")
    ap.add_argument("--all_trajectories", action="store_true",
                    help="predict and score every trajectory instead of the paper selection")
    ap.add_argument("--metrics_only", action="store_true", help="score the saved predictions, run no model")
    args = ap.parse_args()
    args.names = list(BENCHMARKS) if args.benchmarks == "all" else args.benchmarks.split(",")
    unknown = sorted(set(args.names) - set(BENCHMARKS))
    if unknown:
        ap.error(f"unknown benchmarks {unknown}; choose from {', '.join(BENCHMARKS)}")
    args.use_selection = not (args.all_trajectories or args.limit)
    return args


def trajectories_to_predict(ds: Dataset, name: str, args: argparse.Namespace) -> Dataset:
    """This shard's part of the trajectories the metrics need (or the first --limit ones)."""
    subsets = metric_subsets(ds, name) if args.use_selection else None
    if subsets is not None:
        ds = keep_ids(ds, set().union(*subsets.values()))
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    return ds.shard(args.num_shards, args.shard_id, contiguous=True)


def predict(model: RoboProgress, ds: Dataset, out_path: str, batch_size: int) -> None:
    """Predict every trajectory of `ds` not yet in `out_path`, appending one record per trajectory."""
    done = saved_ids(out_path)
    meta = ds.remove_columns("frames")
    todo = [i for i, rid in enumerate(meta["id"]) if rid not in done]
    print(f"  {len(todo)} trajectories to predict ({len(done)} already in {out_path})", flush=True)
    with open(out_path, "a") as f:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            rows = ds.select(batch)
            outputs = model.predict_batch(rows["task"], rows["frames"])
            for i, out in zip(batch, outputs):
                row = {c: meta[i][c] for c in META_COLUMNS if c in meta.column_names}
                f.write(json.dumps(prediction_record(row, out)) + "\n")
            f.flush()
            print(f"  {start + len(batch)}/{len(todo)}", flush=True)


def predict_benchmarks(args: argparse.Namespace) -> None:
    model = RoboProgress.from_pretrained(args.model, base_model_id=args.base_model)
    for name in args.names:
        print(f"=== {name}", flush=True)
        ds = trajectories_to_predict(load_benchmark(args.dataset, name), name, args)
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        predict(model, ds, os.path.join(args.out, name, f"predictions_{args.shard_id}.jsonl"), args.batch_size)


def score_benchmarks(args: argparse.Namespace) -> dict[str, dict]:
    """Metrics of every benchmark with saved predictions."""
    metrics = {}
    for name in args.names:
        records = read_predictions(args.out, name)
        if records:
            subsets = metric_subsets(load_benchmark(args.dataset, name), name) if args.use_selection else None
            metrics[name] = benchmark_metrics(name, records, subsets)
    return metrics


def print_metrics(metrics: dict[str, dict]) -> None:
    for name, m in metrics.items():
        n = m["n"] if "n" in m else m["n_ranking"]
        print(f"{name:18s} n={n:5d}  " + "  ".join(f"{k}={m[k]:.3f}" for k in BENCHMARKS[name].reported if k in m))


def main():
    args = parse_args()
    if not args.metrics_only:
        predict_benchmarks(args)
        if args.num_shards > 1:
            print("Shard done; run again with --metrics_only once every shard has finished.")
            return
    metrics = score_benchmarks(args)
    path = os.path.join(args.out, "metrics.json")
    with open(path, "w") as f:
        json.dump(metrics, f, indent=1)
    print_metrics(metrics)
    print("wrote", path)


if __name__ == "__main__":
    main()
