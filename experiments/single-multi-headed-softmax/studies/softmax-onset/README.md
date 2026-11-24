# One-layer softmax ICL onset versus input dimension and context length

This study asks when eight-head softmax attention learns in-distribution,
noiseless Gaussian linear regression as input dimension `d` or labeled-context
length `N` changes. Each prompt has `N` paired tokens `(x_i, y_i)` and a final
query `(x_q, 0)`, with `y_i = w·x_i`, `w,x_i,x_q ~ N(0,I_d)` independently for
each prompt. One minibatch update uses 128 complete prompts and supervises only
their final query labels. Training draws fresh prompts each update; validation
uses a separate fixed stream. All optimizers and learning rates at the same
`(d,N,seed)` receive identical model initialization and identical prompts.

The model has width 256, eight heads of width 32, one self-attention layer,
softmax over all context tokens plus the query token, a residual path, and a
scalar readout. Q, K, V and output projections are separate. There is no
LayerNorm, MLP, positional embedding, bias or dropout. Weight entries are
Gaussian with common standard deviation 0.05, except the attention output
matrix uses `0.05/sqrt(2)`. All main runs use this same initialization. This is
**Garg-inspired**, not the paper's exact 12-layer GPT-2 with interleaved
`x_i,y_i` tokens and all-position supervision. That faithful reproduction is
already tracked in [`studies/garg-softmax`](../garg-softmax/README.md). Results
from these two architectures must be labeled separately.

## What onset means

With `N<d`, no predictor can recover all of `w` from noiseless context. The
Gaussian posterior-mean prediction is `x_q·Proj_span(X) w`; with `N>=d`, it is
`x_q·w` almost surely. Its population normalized risk is `max(1-N/d,0)`.
The evaluator computes that posterior mean on each held-out prompt and reports

`learned_fraction = 1 - mean((model_prediction - posterior_mean)^2) / mean(posterior_mean^2)`.

Zero prediction scores 0; the Bayes predictor scores 1. An onset is the first
**sustained** evaluation crossing of 0.1 (visible learning) or 0.5 (half the
available signal), using two consecutive measurements. The zero-label control
measures whether predictions actually depend on context labels. Raw MSE/d and
the zero-predictor and Bayes risks are saved alongside the onset metric. The
old linear-attention floor `(d+1)/(N+d+1)` is not used as a softmax optimum.
Noncrossing trajectories are right-censored at 12,000 updates; they are never
recorded as onset zero or discarded from the denominator.

## Training plan

The frozen [plan](plan.json) has two stages. A pilot trains one seed at
`(d,N)=(8,31),(32,63)` for 3,000 updates, with five rates per optimizer.
Selection uses the area under Bayes-relative learning plus its final value,
averaged across the anchors. No main sweep starts unless every optimizer has a
stable candidate with mean score above 0.1. The selected rate is locked before
the main study. This is optimizer-specific rate tuning; batch size, seed, data,
model, loss, evaluation and maximum update budget stay matched.

The main study runs three new seeds per optimizer. The dimension axis uses
`d=4,8,16,32,64,128` at `N=31`; the context axis uses
`N=3,7,11,17,31,47,63,127` at `d=8`. The shared `(8,31)` cell is trained
only once per optimizer and seed, giving 13 cells and 117 main trajectories.
The full Cartesian grid and the 0.02 initialization control are deferred until
the axes establish a useful range. No SGD cell is silently skipped.

Training uses FP32, no TF32, no weight decay, no gradient clipping and one
GPU. Muon uses the repository's pinned five-iteration Newton–Schulz update on
Q/K/V/output matrices and auxiliary Adam on input/output readouts. Its
momentum is 0.95. SGD uses no momentum; Adam uses betas (0.9,0.999).

All jobs use the shared `ICL_ARTIFACT_ROOT`, run registry and exclusive GPU
reservation. The launcher refuses another GPU process. It stores a source and
config hash, one resumable optimizer checkpoint, complete evaluation records
and per-run status. The pilot and main phases are separate explicit commands:

```bash
export ICL_ARTIFACT_ROOT=/absolute/shared/artifact/path
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 .venv/bin/python -m icl.softmax_onset.study pilot

# After the pilot's locked-rates.json has been reviewed:
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 .venv/bin/python -m icl.softmax_onset.study axes
```

Review `artifacts/softmax-onset/manifest.json` and
`locked-rates.json` before the axes phase. The run identities include source
hashes, so editing training code after the pilot requires a deliberate new
study version rather than silently resuming incompatible trajectories.

Analysis is read-only and produces `onset-summary.json`,
`onset-heatmap.png`, `onset-vs-d.png`, `onset-vs-N.png`,
`loss-curves-vs-d.png`, `loss-curves-vs-N.png`, and `final-mse-vs-d.png`
under the shared artifact root:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -m icl.softmax_onset.analysis
```

Only completed three-seed cells appear as median onset lines. Downward
triangles at the last measured update denote runs whose half-signal onset was
not observed within the budget.

To queue both phases behind another GPU workload, start the background waiter:

```bash
ICL_ARTIFACT_ROOT=/absolute/shared/artifact/path .venv/bin/python -c \
  'from icl.softmax_onset.queue import start; print(start())'
```

It waits without using the GPU. When the device becomes free, the pilot uses
the shared exclusive reservation. The axes phase starts only if pilot rate
selection passes its predefined gate. `queue-state.json` and `queue.log` show
whether it is waiting, running, completed or stopped on an error. Repeating
`start()` returns the existing live worker instead of creating another queue.
