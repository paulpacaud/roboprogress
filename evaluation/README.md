# Evaluation

Scores RoboProgress on the five benchmarks of
[paulpacaud/RoboticRewardModels-Benchmarks](https://huggingface.co/datasets/paulpacaud/RoboticRewardModels-Benchmarks).

| Config | Benchmark | Trajectories | Metrics |
| --- | --- | --- | --- |
| `rbm_ood` | RBM-OOD | 571 | τa, VOC (mean over its 6 source datasets) |
| `manirewardbench` | ManiRewardBench | 653 | τa, VOC |
| `roboprogbench_ood` | RoboProgBench-OOD | 1,094 | τa, VOC\*, PTA |
| `robofac` | RoboFAC (real-world split) | 1,204 | balanced accuracy, F1 |
| `vifailback` | ViFailBack | 5,202 | balanced accuracy, F1 |

Object bounding-box and action-primitive annotations for RoboProgBench-OOD are coming soon.

To follow prior work's protocols, some metrics are computed on a subset of a benchmark, drawn from the dataset with a
fixed seed by [data/selection.py](data/selection.py):

- τa uses the tasks with more than one outcome (on RBM-OOD, at most 20 of them per source);
- VOC uses the successful trajectories (on RBM-OOD, 30 per source; on RoboProgBench-OOD, every trajectory with an
  annotated progress curve).

Failure detection uses every trajectory. `--all_trajectories` scores every trajectory instead.

```bash
python -m evaluation.run_eval --benchmarks all --out results/                  # one GPU
python -m evaluation.run_eval --benchmarks robofac --limit 32 --out smoke/     # smoke test (every trajectory scored)
```

To use several GPUs, run one process per shard with `--num_shards N --shard_id i`, then
`--metrics_only` to merge the shards and score them. Predictions are saved per trajectory in
`results/<benchmark>/predictions_<shard>.jsonl`. A restart skips the trajectories already done.

The model reads 8 frames evenly spaced over each episode, taken from the 32 frames stored in the dataset.

Run the commands from the repository root.

## Code layout

```
evaluation/
  run_eval.py               entry point: predict each benchmark, then score the saved predictions
  config.py                 the protocol: the benchmarks, how each is scored, the selection seed and caps
  data/
    dataset.py              load a benchmark (hub or local copy), keep the trajectories to predict
    selection.py            which trajectories each metric uses
    predictions.py          the saved prediction records (predictions + targets), reading them back
  metrics/
    progress.py             τa, VOC, VOC*, PTA
    failure_detection.py    balanced accuracy, F1
    scoring.py              one benchmark's metrics: selected trajectories, per-source average, real-only rows
```

A run: `run_eval` loads each benchmark (`data/dataset.py`), keeps the trajectories `data/selection.py` picks, runs
the model and saves one record per trajectory (`data/predictions.py`); scoring reads the records back and computes
the metrics (`metrics/scoring.py`).

## Expected results

`paulpacaud/RoboProgress-Qwen3VL-4B` with `--benchmarks all` (bf16, one H100):

| Benchmark | Results |
| --- | --- |
| RBM-OOD | τa 0.751, VOC 0.960 |
| ManiRewardBench | τa 0.784, VOC 0.963 |
| RoboProgBench-OOD | τa 0.830, VOC\* 0.579, PTA 0.786 |
| ViFailBack | balanced accuracy 0.945, F1 0.947 |
| RoboFAC | balanced accuracy 0.890, F1 0.896 |

## Metrics

- **τa**: Kendall's τa between the last-frame progress and the outcome (successful > suboptimal > failure), averaged
  over tasks.
- **VOC**: Pearson correlation between predicted progress and elapsed time on successful trajectories (on
  RoboProgBench-OOD, against the annotated progress curve).
- **VOC\***: VOC on the rising and on the falling pieces of the annotated progress curve, the second one negated,
  averaged with equal weight.
- **PTA**: share of frame-to-frame transitions whose predicted change has the sign of the annotated change, averaged
  equally over rising and falling transitions.
- **Failure detection**: an episode counts as successful if its final progress is > 0.9 and its final success
  probability is > 0.5. Success is the positive class; F1 is prevalence-balanced.

`metrics.json` also reports RoboProgBench-OOD on its real-robot rows only (`real_only`). The other rows are simulator
rollouts.
