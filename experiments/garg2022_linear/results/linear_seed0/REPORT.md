# Independent linear-regression reproduction

Source: [Garg et al., arXiv:2208.01066v3](https://arxiv.org/abs/2208.01066v3).
Implementation was written from the paper and general framework documentation. The authors' repository and checkpoints were not accessed.

Pipeline status: **complete**. 500,000 updates, held-out learning curves, all specified shifts, and gradient probes completed.

## Checkpoint at 10,000 updates

1280 fresh prompts per context length; 90% bootstrap confidence intervals.

| Context examples | Transformer error (90% CI) | Least squares | Paper error |
|---:|---:|---:|---:|
| 0 | 1.02268 (0.954294, 1.0929) | 1.02176 | — |
| 10 | 0.95435 (0.883474, 1.01951) | 0.470211 | — |
| 20 | 1.13038 (1.05273, 1.20895) | 1.75535e-09 | 0.02 |
| 40 | 1.16148 (1.08141, 1.24254) | 7.52584e-15 | 0.0006 |

This checkpoint is preliminary and has not reached the paper's 500,000-update budget.

## Checkpoint at 50,000 updates

1280 fresh prompts per context length; 90% bootstrap confidence intervals.

| Context examples | Transformer error (90% CI) | Least squares | Paper error |
|---:|---:|---:|---:|
| 0 | 1.0239 (0.955016, 1.09471) | 1.02176 | — |
| 10 | 0.685234 (0.637335, 0.732898) | 0.470211 | — |
| 20 | 0.691156 (0.644955, 0.737211) | 1.75535e-09 | 0.02 |
| 40 | 0.699144 (0.65509, 0.749761) | 7.52584e-15 | 0.0006 |

This checkpoint is preliminary and has not reached the paper's 500,000-update budget.

## Checkpoint at 100,000 updates

1280 fresh prompts per context length; 90% bootstrap confidence intervals.

| Context examples | Transformer error (90% CI) | Least squares | Paper error |
|---:|---:|---:|---:|
| 0 | 1.02179 (0.953871, 1.09162) | 1.02176 | — |
| 10 | 0.550239 (0.509626, 0.592246) | 0.470211 | — |
| 20 | 0.532969 (0.493968, 0.571007) | 1.75535e-09 | 0.02 |
| 40 | 0.538939 (0.501731, 0.58075) | 7.52584e-15 | 0.0006 |

This checkpoint is preliminary and has not reached the paper's 500,000-update budget.

## Checkpoint at 250,000 updates

1280 fresh prompts per context length; 90% bootstrap confidence intervals.

| Context examples | Transformer error (90% CI) | Least squares | Paper error |
|---:|---:|---:|---:|
| 0 | 1.02172 (0.954099, 1.0914) | 1.02176 | — |
| 10 | 0.481631 (0.448329, 0.517974) | 0.470211 | — |
| 20 | 0.40093 (0.371422, 0.427375) | 1.75535e-09 | 0.02 |
| 40 | 0.401375 (0.37138, 0.433317) | 7.52584e-15 | 0.0006 |

This checkpoint is preliminary and has not reached the paper's 500,000-update budget.

## Checkpoint at 500,000 updates

1280 fresh prompts per context length; 90% bootstrap confidence intervals.

| Context examples | Transformer error (90% CI) | Least squares | Paper error |
|---:|---:|---:|---:|
| 0 | 1.02171 (0.954013, 1.09143) | 1.02176 | — |
| 10 | 0.481707 (0.449174, 0.517249) | 0.470211 | — |
| 20 | 0.376393 (0.350483, 0.401642) | 1.75535e-09 | 0.02 |
| 40 | 0.350941 (0.323868, 0.382196) | 7.52584e-15 | 0.0006 |

This checkpoint reached the paper's update budget. The table reports observed differences; reaching the budget alone does not establish agreement with the paper.

## Distribution shifts

| Shift | Context examples | Transformer error | Least squares error |
|---|---:|---:|---:|
| noisy | 40 | 0.462146 | 0.106646 |
| orthants | 40 | 0.516453 | 1.5147e-14 |
| orthogonal | 19 | 1.0838 | 1.03554 |
| repeat | 40 | 0.224843 | 1.79546e-15 |
| scale_w:0.333333333333 | 40 | 0.362897 | 7.0018e-15 |
| scale_w:0.5 | 40 | 0.355857 | 7.52584e-15 |
| scale_w:2 | 40 | 0.362388 | 7.52584e-15 |
| scale_w:3 | 40 | 0.403369 | 7.52313e-15 |
| scale_x:0.333333333333 | 40 | 0.481751 | 7.13521e-15 |
| scale_x:0.5 | 40 | 0.390437 | 7.52584e-15 |
| scale_x:2 | 40 | 1.05218 | 7.52584e-15 |
| scale_x:3 | 40 | 1.39409 | 7.46917e-15 |
| skewed | 40 | 1.34353 | 7.36081e-15 |
| subspace | 40 | 0.0437589 | 8.40261e-15 |

## Scope and assumptions

The active experiment is one seed of the standard d=20 linear task (Figures 2–4 and linear distribution shifts in Appendix B). Capacity/dimension sweeps, finite-data ablations, three-seed variance studies, and other function families have not been run.

The paper specifies architecture dimensions, training objective, optimizer, curriculum, and prompt distributions. GPT-2 details not explicitly stated in the paper are recorded in ../../PROTOCOL.md. This is an independent scientific implementation, not an exact reconstruction of an unpublished configuration.

For isotropic noiseless linear regression, the expected minimum-norm least-squares error is max(1-k/d, 0). Errors are divided by d; scaled-input/weight experiments additionally divide by scale squared. Noisy-query targets include independent observation noise, contributing an irreducible normalized error of 1/20.

All plots and numerical evaluation files are stored alongside the checkpoint-specific evaluations.
