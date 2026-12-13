# Final-revision experiments for paper 97 (frozen 2026-12-11, before any new run)

Paper: "Optimizer Choice and the Emergence of In-Context Learning in Softmax Attention" (CS182/282A final report).
Request: the user, 2026-12-11, after reading the four reviews: "run whatever experiments are required and save the
text only edits". This file fixes every run, seed, budget and analysis rule before the first new run. Changes made
after this point go in `logs/DEVIATIONS.md` with a time and a reason.

Code: `/scratch/aniketsadashiva/icl-softmax-conditioning/experiments/single-multi-headed-softmax` (study tree,
partly untracked in git). Every new run must carry the source hash `batchtrain.identity(G.PLAN["training"])`
= `3aa1365b64e4a61757c80f4d3e9adfcb2e5681d7fd06176fd31287fba79fe01e`, the same as the seed-10 sweep and the
batch-64 confirmation runs, unless the run needs new code (E4 only; its hash adds the wrapper file).
Interpreter: `/scratch/aniketsadashiva/icl-optimizer-study/.venv/bin/python` (Python 3.11.5, torch 2.9.1+cu128 from
the user site), `PYTHONPATH=src`, `PYTHONDONTWRITEBYTECODE=1`.

Shared definitions (identical to the paper and to `tmp/scaling-d20n40/export_scaling_data.py`):
- learned fraction (LF): `softmax_onset.data.evaluate` on 2,048 validation prompts.
- level (final LF): median LF over the evaluations in the last 128,000 prompts (2,000 updates at batch 64).
- relative onset: first of two consecutive evaluations with LF >= level / 2; level < 0.05 counts as not learning.
- absolute onset at a threshold T: first of two consecutive evaluations with LF >= T; "not reached" otherwise.
- evaluation points (scaling runs): every 16 updates up to update 8,000, then every 200 updates, and the last update.
  (kappa-sweep runs: every 16 updates up to 4,000, then every 200.)

## E1. Seeds 11 and 12 for the dimension and context-length sweeps (all four reviewers)
- Same 10 points as seed 10: d in {4, 8, 16, 20, 32, 64} at N = 40, and N in {10, 20, 80, 160} at d = 20; kappa = 1;
  batch 64; 72,000 updates; each optimizer at its kappa = 1, batch-64 selection (Muon lr 0.03, momentum 0.2, aux lr
  1e-5; Adam lr 3e-4, beta1 0.6, beta2 0.9999; SGD lr 0.01, momentum 0.95).
- Seeds 11 and 12: the seeds the batch grid's plan already lists for the sweeps (`scaling.seeds` = [10, 11, 12]).
- Jobs built exactly as `tmp/scaling-d20n40/scaling_d20.py` (batchgrid.job(..., "scaling"), steps 72,000), CUDA,
  NVIDIA A100 80GB PCIe, so the device matches seed 10 (the device changes the prompt stream, not the model).
- 60 runs. Seed-10 outcomes are read from `tmp/scaling-d20n40/results-72k` (not rerun).

## E2. Onset at shared thresholds, next to the relative onset (reviewers 1, 2, 5)
- For every E1/seed-10 run: level, relative onset, absolute onset at T in {0.1, 0.2, 0.3, 0.4}.
- Primary shared threshold T = 0.2 (fixed now: it is below the seed-10 level of Adam and Muon at every point; SGD at
  d = 64 may not reach it, which is reported as "not reached").
- Per point: median and range over seeds 10-12; a median needs at least two of three seeds to reach the threshold.
- Paired comparison per seed: which optimizer reaches each threshold first.

## E3. Learning-rate retune at d = 64 (reviewers 1, 3, 5)
- d = 64, N = 40, kappa = 1, batch 64, 72,000 updates, CUDA. Tuning seed 501 (the batch study's tuning seed, never used
  for reported numbers). Only the learning rate changes; the other hyperparameters stay at the kappa = 1 selections.
- Starting windows (values from the batch-bracket ladders): Adam {3e-5, 1e-4, 3e-4, 1e-3, 3e-3}; Muon {0.003, 0.01,
  0.03, 0.1, 0.2}; SGD {0.001, 0.003, 0.01, 0.03, 0.1}. If a best (under either criterion) is at the end of its window,
  the next ladder value beyond it is added, until both bests have a neighbour on each side or sit at a ladder end.
- Criterion A (the paper's tuning rule): highest LF averaged over the first 256,000 prompts (4,000 updates; trapezoid
  over the evaluations). Criterion B: highest level (final LF). Diverged runs are ineligible; ties go to the lower rate.
- Confirmation: the criterion-A and criterion-B selections of each optimizer on seeds 10, 11, 12 (runs at the
  original setting come from E1 and seed 10). Report the full scan and the confirmed medians and ranges.

## E4. Control for Muon's Adam-trained read-in and read-out (reviewers 1, 3, 5)
- "Adam + Muon's read-in/read-out settings": torch.optim.Adam with two groups. Query, key, value, output: the Adam
  arm's batch-64 selection at that kappa (lr 3e-4; betas 0.6/0.9999, 0.6/0.99999, 0.8/0.999999 at kappa 1/10/100).
  Read-in, read-out: the Muon arm's auxiliary Adam at that kappa (lr 1e-5, 1e-4, 1e-4; betas 0.9/0.95; eps 1e-8).
  No weight decay. Only the optimizer differs from the Adam arm, through a wrapper of `core.make_optimizer`.
- kappa in {1, 10, 100}, d = 20, N = 40, batch 64, 24,000 updates, seeds 601-603, CPU (2 threads), the batch-bracket
  confirmation job (per-direction probe, loss log, final tests), so every run pairs with the existing Adam and Muon
  confirmation runs of the same kappa and seed. 9 runs.
- Reading rule, fixed now: onset (LF >= 0.5, two consecutive evaluations) median over seeds. If the control's median is
  nearer Adam's median than Muon's, the read-in/read-out settings do not explain Muon's lead; if nearer Muon's, they do.
  Per-direction half-gap times at kappa = 10 and 100 are reported alongside.

## E5. Cost per update (reviewer 2)
- Per-update training time (prompt generation, forward, backward, optimizer step; no evaluation) of each optimizer at
  its kappa = 1, batch-64 setting, at (d, N) = (20, 40) and (64, 40).
- GPU: one process alone on the A100 (no other process on the card, ours included); 300 warm-up and 2,000 timed
  updates, synchronized; 3 repeats; median ms per update. CPU: an idle Xeon Gold 6330 node, 2 threads as in the CPU
  runs; 50 warm-up and 500 timed updates; 3 repeats. Node load is recorded with each measurement.
- Floating-point operations per update from torch.utils.flop_counter (forward+backward and optimizer step).
- Derived: time and operations to onset = onset updates x per-update cost, for Table 2 settings and the d sweep.

## E6. Figure 5 checks (reviewer 1), existing data only
- From `tmp/poster-20261206/floor/poster_b64_directions.json` (seeds 601-603): per-seed half-gap times per direction,
  per-seed Adam/Muon ratio at the weakest timed direction, `floor_robustness.py` output, and error traces of directions
  13 and 14 at kappa = 100 with starting error, reference floor and half-gap level marked.

## E7. Training-loss curves (reviewer 3), existing and new runs
- `train_loss.npy` of the batch-64 kappa-sweep confirmation runs and of the d/N sweep runs; smoothed, median over seeds.

## E8. Figures
- Figures 2 and 3 with three seeds (median and range): relative onset, onset at T = 0.2, and level.
- SGD context-length check (reviewer 1): with the three-seed medians at N >= 40, compare the fit m* = A / kappa_N with
  a constant; report both residuals.
