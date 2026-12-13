# Final-revision experiments: results (2026-12-11)

Protocol: `PROTOCOL.md` (frozen before the first run). Deviations: `logs/DEVIATIONS.md` (SGD tuning criterion, an
extra Muon confirmation, and the move of unfinished runs from GPU to CPU). Exact commands and hosts:
`logs/LAUNCHES.md`. Tables behind every number: `results/analysis/*.md`, made by `scripts/analyze.py`.
Runs: 60 on the A100s (`results/gpu/`), 43 on CPU (`results/cpu-sweeps/`), 9 control runs (`results/cpu-hybrid/`).

## Bottom line for the paper
1. Muon's per-update lead is robust: three seeds, tight ranges, Muon first in 3 of 3 seeds at every shared
   threshold for d >= 16 and at every context length. At d = 4-8 Adam and Muon are even.
2. The lead comes from the orthogonalized attention-matrix updates, not from Muon's Adam-trained read-in/read-out.
3. At d = 64 the "3.1x" survives three seeds (3.4x) and retuning (best rate against best rate: 1.7x at LF 0.4 to
   4.5x at the relative onset). Retuning does not speed up Adam's onset at d = 64. But Muon's d = 20 learning rate
   is too high there: it ends lower (0.43 vs 0.50). Tuned for final level, both reach 0.57 and Adam gets there first.
4. Per update is not per unit of compute: a Muon update costs 1.9x the arithmetic of an Adam update here, and 4x the
   CPU time. At d = 20 Muon needs 11-35% more operations than Adam to reach onset; at d = 64 it needs 1.8x fewer.

## E1/E2. Three seeds for the dimension and context-length sweeps, shared thresholds (all reviewers)
Seeds 10-12, 72,000 updates, original settings (tuned at d = 20). Device per (point, seed) group in
`results/analysis/sweeps.md` (seed 10 and most of seeds 11-12 on the A100; d = 32, d = 64, N = 10, N = 20 at seeds
11-12 on CPU, whole groups). Onset in updates, median over seeds:

| d (N = 40) | 4 | 8 | 16 | 20 | 32 | 64 |
|---|---|---|---|---|---|---|
| Muon, relative onset | 80 | 112 | 160 | 176 | 256 | 864 |
| Adam, relative onset | 80 | 96 | 224 | 304 | 768 | 2,912 |
| SGD, relative onset | 2,032 | 3,360 | 4,928 | 6,480 | 8,800 | 21,000 |
| Adam / Muon, relative | 1.00 | 0.86 | 1.40 | 1.73 | 3.00 | 3.37 |
| Adam / Muon, LF 0.2 | 1.00 | 1.00 | 1.50 | 1.70 | 2.87 | 3.63 |
| Adam / Muon, LF 0.4 | 1.00 | 0.86 | 1.50 | 1.69 | 2.31 | 1.37 |
| final LF Muon / Adam | 0.88 / 0.88 | 0.80 / 0.80 | 0.67 / 0.67 | 0.62 / 0.62 | 0.50 / 0.51 | 0.43 / 0.50 |

| N (d = 20) | 10 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|
| Adam / Muon, relative | 1.94 | 1.77 | 1.73 | 1.45 | 1.50 |

- From d = 4 to 64, Muon's onset rises 10.8x (fit d^0.79) and Adam's 36x (d^1.32). Single-seed values were 9.3x and
  44x; the abstract should use the three-seed numbers.
- Paired (same seed, same prompts): Muon first in 3 of 3 seeds at every target for d >= 16 and every N; at d = 4 one
  seed each way and one tie; at d = 8 Adam first in 2 of 3 seeds (relative onset and LF 0.4).
- SGD: the sqrt(d) fit (d <= N) is within 22%; at d = 64 SGD is 2.1x later than the fit (2.8x with one seed). For
  context length, the A / kappa_N fit (N >= d) is within 9%, and at N >= 2d a constant fits within 5.3% versus 3.4% for
  the curve, with overlapping seed ranges: the data cannot tell the two apart. N = d/2 is 1.3x later than the fit.
- Figures: `figures/scaling_dim_onset_3seeds.pdf`, `figures/scaling_context_onset_3seeds.pdf` (drop-in replacements
  for Figs 2-3 with range bars) and `figures/scaling_shared_threshold_and_level.pdf` (onset at LF 0.2 and final LF).

## E3. Learning-rate retune at d = 64 (reviewers 1, 3, 5)
Scan on the tuning seed 501 (`results/analysis/e3_scan.md`, learning rate only). Selections: criterion A (the paper's
early-learning rule) Adam 1e-4, Muon 0.03 (the original), SGD 0.003; criterion B (final level) Adam 3e-5, Muon 0.001,
SGD 0.003. Every best is bracketed (Muon's ladder was extended to its end, 0.0003: level 0.519 < 0.537).

Three-seed confirmation, all rates paired within each seed, on CPU (`results/analysis/e3_confirm.md`):

| rate | final LF | relative onset | LF 0.2 | LF 0.3 | LF 0.4 |
|---|---|---|---|---|---|
| Adam 3e-4 (original) | 0.499 | 3,424 | 2,832 | 4,144 | 6,128 |
| Adam 1e-4 (A) | 0.554 | 3,472 | 2,960 | 3,856 | 5,328 |
| Adam 3e-5 (B) | 0.574 | 6,848 | 5,648 | 7,056 | 10,000 |
| Muon 0.03 (original, A) | 0.435 | 768 | 720 | 1,472 | 4,544 |
| Muon 0.01 (extra) | 0.523 | 1,664 | 1,296 | 1,936 | 3,104 |
| Muon 0.001 (B) | 0.572 | 12,200 | 10,400 | 12,800 | 16,800 |
| SGD 0.01 (original) | 0.189 | 21,000 | 34,600 | never | never |
| SGD 0.003 (A, B) | 0.392 | 30,800 | 34,000 | 42,800 | 61,000 |

| Adam vs Muon | relative | LF 0.2 | LF 0.3 | LF 0.4 | Muon first (seeds) |
|---|---|---|---|---|---|
| original settings | 4.46x | 3.93x | 2.82x | 1.35x | 3/3 at every target |
| criterion A against A | 4.52x | 4.11x | 2.62x | 1.17x | 3/3, 2/3 at LF 0.4 |
| criterion B against B | 0.56x | 0.54x | 0.55x | 0.60x | 0/3: Adam first |
| best rate per target | 4.46x | 3.93x | 2.62x | 1.72x | |
| Adam 1e-4 vs Muon 0.01 | 2.09x | 2.28x | 1.99x | 1.72x | 3/3 at every target |

Reading:
- Adam is not mistuned at d = 64 in the sense the reviewers suspected: no rate speeds up its onset (3,424 at 3e-4,
  3,472 at 1e-4, slower below). A lower rate only raises its final level (0.499 -> 0.574).
- Muon's original rate is too high for d = 64 (final level 0.435). Lower rates raise its level to Adam's (0.572 vs
  0.574) but slow its start; at 0.01 it still beats Adam's best rate at every target in every seed (1.7-2.3x) while
  ending at 0.523 vs 0.554.
- The honest claim at d = 64: Muon gets to a given level of in-context learning sooner unless both optimizers are
  tuned for the final level, in which case Adam is faster and they end equal.
- SGD was mistuned at d = 64 (final level 0.189 at the original rate, 0.392 at 0.003).
- The same jobs run on GPU and CPU (five pairs) agree to within 0.02 in final level and about 20% in onset, with no
  consistent direction, so mixing devices across groups does not bias the results.

## E4. Muon's Adam-trained read-in/read-out does not explain its lead (reviewers 1, 3, 5)
Control: the Adam arm with only its read-in and read-out moved to Muon's auxiliary Adam settings (Muon's aux rate,
betas 0.9/0.95), query/key/value/output unchanged; same seeds (601-603), prompts and initial weights as the paper's
batch-64 runs. The wrapper given Adam's own settings reproduced the original Adam run bit for bit.

| kappa | Adam onset (median [seeds]) | control | Muon | weakest timed direction: Adam / control / Muon |
|---|---|---|---|---|
| 1 | 432 [432, 592, 384] | 432 [432, 480, 400] | 256 [304, 256, 240] | j = 20: 352 / 336 / 192 |
| 10 | 352 [304, 400, 352] | 352 [320, 400, 352] | 208 [208, 192, 208] | j = 20: 6,600 / 7,600 / 1,376 |
| 100 | 160 [144, 208, 160] | 176 [160, 208, 176] | 112 [96, 112, 112] | j = 13: 6,200 / 8,600 / 848 |

By the protocol's rule (nearer Adam's median than Muon's) the read-in/read-out settings do not explain Muon's lead at
any kappa. (Adam and Muon onsets recomputed from the run logs equal the paper's Table 4.)

## E5. Cost per update (reviewer 2)
CPU (armada1, idle Xeon Gold 6330, 2 threads; the hardware of the paper's kappa and batch-size runs), training step
only, median of 3 repeats:

| d | SGD | Adam | Muon | Muon / Adam |
|---|---|---|---|---|
| 20 | 11.6 ms | 11.8 ms | 48.7 ms | 4.1x time, 1.92x FLOP |
| 64 | 12.2 ms | 12.8 ms | 49.5 ms | 3.9x time, 1.88x FLOP |

Matrix-product FLOPs per update: forward+backward 2.18 GFLOP at d = 20 (2.30 at d = 64); Muon's five Newton-Schulz
steps on the four 256 x 256 matrices add 2.01 GFLOP. Cost to onset (Adam / Muon, > 1 means Muon cheaper):

| setting | updates | FLOP | CPU time |
|---|---|---|---|
| d = 20, kappa = 1 / 10 / 100 (Table 4 onsets) | 1.69 / 1.69 / 1.43 | 0.88 / 0.88 / 0.74 | 0.41 / 0.41 / 0.35 |
| d = 20, d sweep (relative onset) | 1.73 | 0.90 | 0.42 |
| d = 64, d sweep (relative onset) | 3.37 | 1.80 | 0.87 |

GPU: not measured cleanly. Both A100s were held by other users' jobs from about 15:51 (armada-fpga) and the day
before (armada); `scripts/gpu_timing_when_free.sh` was left to run the timing if a card freed before 18:20. As an
indication only, in our GPU sweep (20-30 of our runs sharing one card, evaluations included) a Muon run took 1.4-2.0x
as long per update as an Adam run, close to the 1.9x FLOP ratio.

GPU, measured 2026-12-12 13:53 (`results/timing/gpu-armada.json`; the armada A100 was idle, with only our own idle MPS
server on it; host load average about 17 on 112 cores): per update SGD 2.02 / Adam 2.54 / Muon 6.00 ms at d = 20
(Muon / Adam 2.36x) and 2.28 / 2.19 / 5.93 ms at d = 64 (2.70x); Adam's three repeats at d = 20 spread 2.09-2.72 ms.
At about 1 TFLOP/s the GPU is far below peak at this size. Cost to onset in GPU time, Adam / Muon (`results/analysis/cost.md`):
kappa 1 / 10 / 100 at d = 20: 0.71 / 0.72 / 0.61; d sweep at d = 20: 0.73; at d = 64: 1.25. So on the GPU, Muon takes
1.4-1.6x as long as Adam to reach onset at d = 20 and is 1.25x faster at d = 64.

## Checks of the paper's appendix analysis (2026-12-12)
- Adam SNR (`scripts/snr_check.py` on armada1, `results/analysis/snr_check.txt`): in the appendix's first-order
  setting (uniform attention, a_h = 0, isotropic inputs), the per-prompt gradient variance on a diagonal entry of U_h
  tends to d + 7 (in units of (m_h / (d sqrt(d_k)))^2) as N grows; it does not fall as 1/N. SNR_U^2 ≈ B / (d + 7 +
  (d^2 + 5d + 12) / N) matches the Monte Carlo within 15% for d = 4-64 and N = 10-1000; at N = 40, B = 64 it crosses 1
  near d = 30. The draft's SNR^2 ∝ BN/d (flagged there as unchecked) is wrong.
- Muon momentum (`scripts/nesterov_factor.py`, `results/analysis/nesterov_factor.txt`): with the Nesterov update the
  runs use, the appendix's Muon/Adam SNR factor is 2.87 / 0.75 / 0.52 at mu = 0.95 / 0.6 / 0.2 (plain momentum: 3.12 /
  1.00 / 0.61).
- The team's Overleaf draft was corrected with these results: `paper-overleaf-20261212/` (CHANGES.md there).

## E6. Figure 5 checks (reviewer 1)
- Per seed, Adam/Muon at the weakest timed direction: kappa 1 (j = 20) 1.69, 2.75, 1.50; kappa 10 (j = 20) 4.07,
  6.17, 4.12; kappa 100 (j = 13) 5.57, 6.89, 7.31. Muon is faster in all 9 seed pairs
  (`results/analysis/fig5_per_seed.md`, which reproduces the figure's medians exactly).
- Analysis choices (`results/analysis/fig5_robustness.txt`): with half the gap closed, Adam/Muon for all included
  directions is 1.7 / 3.3-5.3 / 3.6-7.3 at kappa 1 / 10 / 100 across cutoffs 0.5-0.7 and theoretical or empirical
  floors. One fragile case: at 80% of the gap with the linear-attention floor and the 0.7 cutoff, the ratio is
  0.9 / 0.8 at kappa 10 / 100, because the softmax model's late error on the weakest included directions stays above
  that floor (by up to 0.13). Pooled over kappa and seeds, Muon is faster in every direction-seed pair once the
  direction's variance is below 1, and the median ratio rises from 1.67 (variance 1-2) to 5.5 (variance 0.2-0.35).
- Directions 13 and 14 at kappa = 100 (`figures/fig5_directions_13_14.pdf`): 14 is excluded only because its floor
  is 0.731 > 0.7, yet both are learned on the same schedule (Muon near 10^3 updates, Adam near 10^4). Figure 5's grey
  region is relabelled "excluded by reference cutoff".

## E7. Training loss (reviewer 3)
The poster's training-loss figure (same batch-64 runs and script as Figure 4) is in the appendix of the edited paper.
