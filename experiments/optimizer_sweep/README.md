# Optimizer sweep: SGD, Adam, AdamW and Muon on one-head linear attention

**Question.** How does the optimizer affect the onset, speed, generalization and persistence of in-context learning?

The model, data and gain metric are Nandan's [one-head linear-attention study](../linear_attention_analytics/README.md), imported unchanged. This folder adds a batched trainer that runs the full hyperparameter grid for four optimizers. It records enough per run that you can choose how to define "best" and what to plot after the sweep, without rerunning anything.

## Design

**Shared across all runs** (Nandan's settings): d = 4, a training context of N = 31 examples, x and w drawn from N(0, I), noiseless labels, a fixed pool of 5,000 training prompts per seed sampled in minibatches of 256, and a half-MSE loss. The only change from Nandan's settings is length: **50,000 updates** instead of 12,001, so the slowest onsets are observed and every run has a long tail for measuring persistence.

**Conditions:** initialization scale ε ∈ {0.01, 0.02, 0.04, 0.08, 0.1} × seeds {10, 11, 12}. Every Q, K and V entry starts as N(0, ε²). Runs that share a seed see identical training prompts, batch order and evaluation prompts, and runs that share a seed and ε also start from identical weights. Comparisons between optimizers are therefore **paired**.

**Hyperparameter grid** (every combination × 15 conditions):

| Optimizer | Swept | Combinations |
|---|---|---|
| SGD | lr {1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1} × momentum {0, 0.9, 0.99} × weight decay {0, 1e-4, 1e-3, 1e-2} | 84 |
| Adam (Garg et al.'s: `torch.optim.Adam`, no weight decay, clipping or schedule) | lr {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1} × β₁ {0, 0.5, 0.9, 0.95} × β₂ {0.9, 0.99, 0.999, 0.9999} × eps {1e-12, 1e-8, 1e-6, 1e-4} | 448 |
| AdamW | Adam's grid × decoupled weight decay {1e-4, 1e-3, 1e-2, 0.1} (weight decay 0 would duplicate Adam) | 1,792 |
| Muon | lr {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3} × momentum {0, 0.9, 0.95, 0.99} × Nesterov {off, on} × weight decay {0, 1e-4, 1e-3, 1e-2, 0.1} (Nesterov is skipped at momentum 0, where it changes nothing) | 280 |

That's 2,604 combinations × 15 conditions = **39,060 runs**, split into 21 chunks of up to 2,240 runs. Plain SGD at lr 0.03, the grid point with momentum 0 and weight decay 0, is exactly Nandan's study.

## What each run records

At **304 evaluation points**: step 0, every step through about step 36, then log-spaced out to step 50,000.

| Metric | Meaning |
|---|---|
| `{train,validation,test}_risk` | MSE/d on 1,024 fixed prompts at N = 31. `train` is the first 1,024 prompts of the training pool, measured the same way as the other two. Use validation to choose hyperparameters and test to report results. |
| `{train,validation,test}_alpha` | Gain: the least-squares projection of predictions onto `h_N = (mean_i y_i x_i)ᵀ x_q`, as in Nandan's study |
| `context{4,8,31}_risk`, `_alpha` | The same two quantities at context lengths 4, 8 and 31, on 2,048 prompts from Nandan's context evaluation |
| `batch_risk_mean`, `batch_risk_max` | Mean and max of the per-step training minibatch MSE/d since the previous evaluation, so spikes between evaluations are caught |
| `norm_{q,k,v}` | Frobenius norm of each weight matrix |
| `update_norm_{q,k,v}` | Size of the most recent update, ‖W_t − W_{t−1}‖ |
| `params` | All 75 weights (Q, K, V) at every evaluation point, so any other metric can be computed later |

Per run: the hyperparameters, ε, seed, and `diverged_step`. A run **diverges** when its loss or weights become non-finite, or its minibatch MSE exceeds 1e8. It is then frozen, and all its metrics from that step on are NaN. `diverged_step` is −1 for runs that never diverged. Each chunk also stores metadata: the device, the git commit, source hashes, the torch version, the runtime, and the zero-predictor risk of each evaluation set (to normalize as in `fit.py`).

**Inactive weights.** Only V's last row and the first d columns of Q affect the output. The other entries always get zero gradient, so they change only through weight decay. They are included in `norm_q` and `norm_v`. Recompute norms from `params` if you want only the active entries.

## How it works and how it was verified

Nandan's model output simplifies to `pred = ⟨QᵀK ⊗ u, z_q ⊗ S⟩ / √5`, where `S = mean_i z_i z_iᵀ` and `u` is V's last row. A prompt therefore enters only through a 125-number feature vector, and a step for thousands of runs is a single matrix multiply ([batched.py](batched.py)). Optimizers take per-run hyperparameters and implement the update equations of torch 2.7's SGD, Adam and AdamW, and of torch 2.9's Muon.

[test_sweep.py](test_sweep.py) checks, in float64:
- predictions and gradients match Nandan's `LinearAttention` to within 1e-12
- batched SGD, Adam and AdamW match `torch.optim` over 40 real training steps, including edge cases (β₁ = 0, eps = 1e-12, momentum 0.99)
- Muon matches a step-by-step reference implementation, and agrees with `torch.optim.Muon` to within that implementation's bfloat16 rounding. The second check runs only with torch 2.9 or later. It passed with torch 2.9.1 during development.
- the SGD reference point reproduces Nandan's `train_one` validation risk and gain at every step
- an interrupted chunk resumes to bit-identical results
- a diverging run is frozen without affecting the other runs in its chunk
- the grid has the expected size and contains no duplicate runs

**One deviation from torch's Muon:** Newton-Schulz orthogonalization runs in float32 rather than bfloat16. With 5×5 matrices, bfloat16 gives no speed benefit and only adds rounding error.

## Running it

Measured cost: about 1.9 h on an Apple-silicon laptop CPU, as an upper bound. A Colab GPU should be faster; the notebook prints a measured estimate. Output is about **4.5 GB**: 3.6 GB of weight trajectories and 0.95 GB of metrics.

**Colab:** open [colab_sweep.ipynb](colab_sweep.ipynb) and follow its first cell. It clones this branch using a `GITHUB_TOKEN` stored in Colab Secrets, runs the tests and a GPU/CPU consistency check, then runs the sweep into Google Drive. If the session disconnects, run the notebook again: it resumes.

**Locally** (Python 3.11):

```bash
pip install -r requirements.txt
python -m unittest test_sweep                          # ~3 s
python runner.py benchmark --device cpu                # projected hours
python runner.py run --output results --device cpu     # resumable; rerun to continue
python runner.py status --output results
```

`--preset smoke` runs a tiny version of the sweep. `--only 'adam-seed10-*'` runs a subset of chunks. Results go to `results/<sweep_id>/chunks/*.npz`. The sweep ID is a hash of the settings and every source file, so results from changed code never mix with old ones.

## Loading results

```python
from load import load_sweep
sweep = load_sweep("results/<sweep_id>")      # params=True also loads weight trajectories (~3.6 GB)
sweep["runs"]["optimizer"], sweep["runs"]["lr"], sweep["runs"]["epsilon"], sweep["runs"]["diverged_step"]
sweep["steps"]                                # [304]
sweep["metrics"]["test_risk"]                 # [304, 39060]
```

`python load.py compare SWEEP_A SWEEP_B` reports the largest differences between matching chunks of two sweeps, for example GPU vs. CPU.

## Plotting

```bash
python plot.py results/<sweep_id>            # ~1 min; writes figures/{main,exploratory}/*.{png,pdf}
python plot.py results/<sweep_id> --onset-alpha 0.5 --converge-frac 0.9 --only main
```

`figures/main/` has one figure per question (onset & speed, generalization, persistence, tuning sensitivity), comparing one selected config per optimizer. `figures/exploratory/` covers the whole grid with no selection rule: landscapes, divergence, ε sensitivity, onset vs. convergence, and every run's curve. The selection rule and metric definitions are in the docstring of [plot.py](plot.py) and in `figures/selected_configs.json`.

## Scope

Task diversity is deferred: every training prompt has its own w. "Persistence" here means stability of the in-context solution over continued training, not a switch to memorizing training tasks. Generalization covers only what Nandan's study measures: held-out prompts and context lengths 4, 8 and 31.
