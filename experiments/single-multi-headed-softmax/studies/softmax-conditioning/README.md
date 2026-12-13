# Input conditioning on the one-layer softmax model

This study repeats the input-conditioning comparison from the 12-layer
experiments on the one-layer, eight-head softmax model of
[`softmax-onset`](../softmax-onset/README.md). The model, initialization, loss,
evaluator, and the Adam and Muon settings are imported from
`icl.softmax_onset` without changes. The only change to the data is the input
covariance:

`x ~ N(0, diag(λ))`, with λ log-spaced from 1 down to 1/κ and rescaled so that
its trace equals `d`. The largest eigenvalue comes first. At κ = 1 the prompts are
identical to `softmax_onset.data.prompts`.

## Design

The frozen settings are in [plan.json](plan.json).

- Task: `d = 20`, `N = 40` paired context tokens and one hidden-label query,
  κ = 1, 10 and 100. The task weights satisfy `w ~ N(0, I)`, and there is no
  label noise.
- Training: batch 128, fresh prompts every update, 12,000 updates, FP32 and no
  TF32. Validation uses 2,048 fixed prompts every 100 updates.
- Optimizers:
  - Adam uses betas (0.9, 0.999).
  - Muon uses momentum 0.95 on the Q, K, V and output matrices, with auxiliary
    Adam at 1e-3 on the read-in and read-out layers.
  - SGD uses momentum 0.9, as in the 12-layer study. `softmax-onset` used none.
- Learning rates: five rates are swept per optimizer and κ on seed 501. If the
  best rate is at an end of the grid, one more rate beyond that end is tried.
  The rate with the lowest final validation MSE/d is selected; ties go to the
  lower rate, and diverged runs are ineligible.
- Confirmation: each selected rate is retrained on seeds 601, 602 and 603.
  Reported held-out numbers use only these seeds.
- Pairing: within each (κ, seed), every optimizer and rate starts from the
  same initial weights and sees the same training and validation prompts. The
  seed formulas are those of `softmax_onset.study.recipe`. The held-out
  prompts (seed 290501) are shared by all runs, and differ across κ only by
  the input scaling.
- Held-out evaluation, on the final checkpoint:
  - query MSE/d after 0, 5, 10, 20 and 40 context examples;
  - zeroed and shuffled context labels;
  - per-direction error `err_j = E[(∂ŷ/∂x_q,j − w_j)²]`, where 0 means
    direction j is learned and 1 means it is ignored.
- Onset: the first of two consecutive evaluations at which the model
  explains at least half the Bayes-available signal, the `softmax-onset` rule.

## Running

From `experiments/single-multi-headed-softmax`, with
`PYTHONPATH=src` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`:

```bash
python tests/test_softmax_conditioning.py                  # checks, including exact replay of saved softmax-onset runs
python -m icl.softmax_conditioning.queue supervise         # one per GPU host; up to 6 runs share a GPU
python -m icl.softmax_conditioning.queue status            # progress and selected rates
python -m icl.softmax_conditioning.analysis                # figures and tables, no training
```

Results go to `artifacts/softmax-conditioning/` (`runs/<id>/`,
`outcomes/<id>.json`, `report/`). A supervisor does not start a job while
another user's process is on its GPU.
