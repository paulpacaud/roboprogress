"""Loading a benchmark and choosing the trajectories to predict."""

from __future__ import annotations

import glob
import os

from datasets import Dataset, load_dataset

from evaluation.config import BENCHMARKS
from evaluation.data.selection import SELECTION_COLUMNS, select


def load_benchmark(dataset: str, name: str) -> Dataset:
    """A benchmark config from the hub, or from a local copy of the dataset repo (offline nodes)."""
    if os.path.isdir(dataset):
        files = sorted(glob.glob(os.path.join(dataset, BENCHMARKS[name].path(name), "*.parquet")))
        return load_dataset("parquet", data_files={"test": files}, split="test")
    return load_dataset(dataset, name, split="test")


def metric_subsets(ds: Dataset, name: str) -> dict[str, list[str]] | None:
    """The trajectories each metric of the benchmark is computed on (None: every trajectory)."""
    return select(name, ds.select_columns(list(SELECTION_COLUMNS)).to_list())


def keep_ids(ds: Dataset, ids: set[str]) -> Dataset:
    """The rows of `ds` whose id is in `ids`, in dataset order."""
    return ds.select([i for i, rid in enumerate(ds["id"]) if rid in ids])
