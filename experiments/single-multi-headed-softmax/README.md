# One-layer multihead softmax ICL onset

Portable source and saved results from the 2026-11-23 single-host GPU study.
The model learns noiseless Gaussian linear regression from prompts with `N`
paired `(x_i,y_i)` tokens and one hidden-label query. It has one softmax
attention layer, eight heads, width 256, and a scalar output. This is
**Garg-inspired**, not the 12-layer, interleaved-token GPT-2 reproduction.
See [the study design](studies/softmax-onset/README.md) for shapes, data law,
optimizers, and the fixed training budget.

## Results included

- 30 learning-rate pilots, each evaluated through 3,000 updates.
- 117 main trajectories (three seeds per optimizer and `(d,N)` cell), each
  evaluated through 12,000 updates without divergence.
- Selected rates: SGD `0.3`, Adam `0.0003`, Muon `0.01`. The rates are shared
  across cells within each optimizer; individual cells were not retuned.
- [Onset heatmap](reports/softmax-onset/onset-heatmap.png),
  [loss curves versus dimension](reports/softmax-onset/loss-curves-vs-d.png),
  [loss curves versus context](reports/softmax-onset/loss-curves-vs-N.png), and
  [final MSE versus dimension](reports/softmax-onset/final-mse-vs-d.png).
- [Full numerical summary](reports/softmax-onset/README.md) and per-run metrics
  under `results/runs/<run_id>/metrics.jsonl`.

The onset score compares the model prediction to the Gaussian Bayes posterior
mean on fresh tasks. Onset is the first of two consecutive evaluations at which
the model explains at least half the signal available from the context. No
crossing by 12,000 updates is censored, never recorded as zero. Results contain
the original manifest, run settings, source hashes, metrics, and summaries.
Model checkpoints are intentionally omitted because they are much larger than
the metrics; they remain in the original shared artifact store.

## Reproduce the figures

Python 3.11 and `uv` are recommended. The copied `pyproject.toml` and `uv.lock`
preserve the original environment. From this folder:

```bash
uv sync --frozen
ICL_ARTIFACT_ROOT="$PWD/results" PYTHONPATH="$PWD/src" \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --frozen python -m icl.softmax_onset.analysis
```

This reads the included metrics and regenerates the PNGs and onset summary in
`reports/softmax-onset/`. It performs no training. The 147 run IDs in the
manifest are content hashes of their settings, training source, and lockfile.

## Train new runs

Use a **different** artifact root from `results/`, since the bundled results
contain metrics but no restart checkpoints. On a single host with a dedicated
GPU and at most 32 CPU cores:

```bash
export ICL_ARTIFACT_ROOT="$PWD/artifacts"
export PYTHONPATH="$PWD/src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
uv run --frozen python -m icl.softmax_onset.study pilot
uv run --frozen python -m icl.softmax_onset.study axes
```

The pilot must pass its predefined gate before the axes run. The launcher
checks the shared registry and refuses an occupied GPU. The Muon source and
license are bundled in `third_party/Muon/` at upstream revision
`f98f1cacc0263b04290753e32be8d498c1efc806`; it is not modified.

CPU checks:

```bash
PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES='' uv run --frozen pytest -q tests/test_softmax_onset.py
```
