# One-head linear attention: SGD training and analytic gain fit

This folder is ready to copy to `experiments/linear_attention_analytics/` in
Aniket's ICL repository. It is self-contained: its Python files import only
packages in `requirements.txt`, and it does not modify the pinned Aniket
snapshot in this repository. Copy this folder's source files and config, not
the large training artifacts.

## Scientific setup

Each prompt has `N` labeled examples and a query:
`[x_1,y_1], ..., [x_N,y_N], [x_q,0]`, with `x,w ~ N(0,I_d)` and
`y_i = w^T x_i`. Each fixed training prompt draws a fresh `w`; the 5,000
prompts are reused by minibatch sampling. Validation and context evaluations
use independent prompts. Observation noise is zero.

The model is one layer with separate learned dense Q, K and V matrices, one
head, score scaling `1/sqrt(d+1)`, **mean** over context tokens, and the query
label coordinate as output. Each Q/K/V entry initially has distribution
`N(0, epsilon^2)`. At each update, SGD minimizes half MSE on a batch of 256.
The initial matrices, training prompts, validation prompts, and batch schedule
use distinct deterministic seeds. Changing epsilon with seed fixed scales
the same initial random matrices, leaving the data and batch schedule paired.

The fitted restricted theory is

```text
g = sqrt(d/(d+1)),  gamma_N = 1 + (d+1)/N
alpha = g a^3
da/dm = clock * a^2 * (1 - gamma_N * g * a^3)
R(m,n) = 1 - 2 alpha(m) + [1 + (d+1)/n] alpha(m)^2
```

`fit.py` fits only the effective initial factor `a(0)` and clock to measured
gain through update 2,000. It fixes the gain plateau to `1/gamma_N`. It then
compares the predicted risk against saved model checkpoints on independent
context prompts, without fitting any context-specific parameter. The measured
gain is the least-squares projection of network predictions onto
`h_N = (mean_i y_i x_i)^T x_q`.

## Reproduce

Use Python 3.11 and a PyTorch installation compatible with the host GPU.
Coordinate GPU access with the host's scheduler; this handoff is a portable
training script, not the shared launcher in Nandan's repository. With the
folder copied into Aniket's repository:

```sh
cd experiments/linear_attention_analytics
python -m venv .venv
.venv/bin/pip install -r requirements.txt
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export ICL_ARTIFACT_ROOT="$PWD/results"
.venv/bin/python experiment.py
.venv/bin/python fit.py
```

The default config trains five initialization scales and three paired seeds:
15 distinct trajectories, each with 12,001 updates and a batch of 256. Edit
`config.json` before starting if a smaller approved study is intended. Runs
are identified by a hash of the resolved training settings and source files;
completed runs are reused, while interrupted runs resume from `latest.pt`.
The source study's larger sweep included additional initializations, dimensions,
contexts, and optimizers; this folder contains the focused SGD fit only.

Outputs go under `$ICL_ARTIFACT_ROOT/linear-head-handoff/`: individual run
specs, checkpoint states, and metric traces in `runs/`; fit parameters and
`gain-fit.png`, `onset-scaling.png`, and `context-fit.png` in `fit/`.
All figures are PNG files.

Before a full run, check the standalone package with
`.venv/bin/python -m unittest -q test_portable`. This test uses only a short
CPU operational run in a temporary directory; it does not produce research
training artifacts.

## Relation to the source study

`model.py` is a copy of `src/icl/qkv/model.py` from Nandan's repository.
`experiment.py` is a small portable implementation of the same data draws,
SGD objective, seeds, and gain measurement. The source trainer uses CUDA
graphs and a shared registry; this handoff uses ordinary eager PyTorch and
has its own artifact IDs. It targets the same scientific protocol but does
not claim bitwise identity with the archived source runs. The analytic fit
and plateau convention follow `src/icl/analysis/qkv_single.py` and
`notes/analytical/analytics.tex`. This distinction matters if comparing
individual checkpoints across repositories.

The copied model has the same SHA-256 hash as the source model. A CPU check
confirmed identical prompts, initial weights, measured gain, and first SGD
update against the source implementation. Applying this folder's fitter to
the source seed-10 baseline metrics reproduced its fitted initial factor
`0.1205395434` and clock `0.0168021145`. A separate standalone CPU smoke run
exercised both command-line entry points and all three PNG outputs.
