# Independent linear-regression reproduction

**Experiment: default input-projection initialization, seed 9281.** Continued from the validated 10,000-step checkpoint with model, Adam, and RNG states restored. The input adapter uses PyTorch Linear defaults; this overrides the input-initialization assumption in PROTOCOL.md. Backbone, output projection, curriculum, learning rate, and total update budget are unchanged. See [EXPERIMENT.json](EXPERIMENT.json) for provenance.

Source: [Garg et al., arXiv:2208.01066v3](https://arxiv.org/abs/2208.01066v3).
Implementation was written from the paper and general framework documentation. The authors' repository and checkpoints were not accessed.

Pipeline status: **complete**. 500,000 updates, held-out learning curves, all specified shifts, and gradient probes completed.

## Checkpoint at 10,000 updates

1280 fresh prompts per context length; 90% bootstrap confidence intervals.

| Context examples | Transformer error (90% CI) | Least squares | Paper error |
|---:|---:|---:|---:|
| 0 | 1.022 (0.95356, 1.0924) | 1.02176 | — |
| 10 | 1.43926 (1.34056, 1.54436) | 0.470211 | — |
| 20 | 1.2703 (1.1893, 1.36248) | 1.75535e-09 | 0.02 |
| 40 | 1.17336 (1.08883, 1.25458) | 7.52584e-15 | 0.0006 |

This checkpoint is preliminary and has not reached the paper's 500,000-update budget.

## Checkpoint at 50,000 updates

1280 fresh prompts per context length; 90% bootstrap confidence intervals.

| Context examples | Transformer error (90% CI) | Least squares | Paper error |
|---:|---:|---:|---:|
| 0 | 1.02276 (0.954344, 1.09323) | 1.02176 | — |
| 10 | 0.483127 (0.448928, 0.51926) | 0.470211 | — |
| 20 | 0.0617861 (0.0553539, 0.0691733) | 1.75535e-09 | 0.02 |
| 40 | 0.00516899 (0.00481728, 0.0055417) | 7.52584e-15 | 0.0006 |

This checkpoint is preliminary and has not reached the paper's 500,000-update budget.

## Checkpoint at 100,000 updates

1280 fresh prompts per context length; 90% bootstrap confidence intervals.

| Context examples | Transformer error (90% CI) | Least squares | Paper error |
|---:|---:|---:|---:|
| 0 | 1.02174 (0.954028, 1.09149) | 1.02176 | — |
| 10 | 0.471314 (0.438333, 0.507112) | 0.470211 | — |
| 20 | 0.0418848 (0.0372134, 0.0471611) | 1.75535e-09 | 0.02 |
| 40 | 0.00176071 (0.00162128, 0.00189648) | 7.52584e-15 | 0.0006 |

This checkpoint is preliminary and has not reached the paper's 500,000-update budget.

## Checkpoint at 250,000 updates

1280 fresh prompts per context length; 90% bootstrap confidence intervals.

| Context examples | Transformer error (90% CI) | Least squares | Paper error |
|---:|---:|---:|---:|
| 0 | 1.02178 (0.954029, 1.09144) | 1.02176 | — |
| 10 | 0.470875 (0.438986, 0.505758) | 0.470211 | — |
| 20 | 0.0282704 (0.0245679, 0.0327869) | 1.75535e-09 | 0.02 |
| 40 | 0.000789603 (0.000727475, 0.000848814) | 7.52584e-15 | 0.0006 |

This checkpoint is preliminary and has not reached the paper's 500,000-update budget.

## Checkpoint at 500,000 updates

1280 fresh prompts per context length; 90% bootstrap confidence intervals.

| Context examples | Transformer error (90% CI) | Least squares | Paper error |
|---:|---:|---:|---:|
| 0 | 1.02177 (0.954064, 1.0914) | 1.02176 | — |
| 10 | 0.471716 (0.438836, 0.507596) | 0.470211 | — |
| 20 | 0.0256353 (0.0209285, 0.0313065) | 1.75535e-09 | 0.02 |
| 40 | 0.000522986 (0.000486053, 0.000566609) | 7.52584e-15 | 0.0006 |

This checkpoint reached the paper's update budget. The table reports observed differences; reaching the budget alone does not establish agreement with the paper.

## Distribution shifts

| Shift | Context examples | Transformer error | Least squares error |
|---|---:|---:|---:|
| noisy | 40 | 0.143101 | 0.106646 |
| orthants | 40 | 0.0130807 | 1.5147e-14 |
| orthogonal | 19 | 1.06365 | 1.03554 |
| repeat | 40 | 0.000474204 | 1.79546e-15 |
| scale_w:0.333333333333 | 40 | 0.0010341 | 7.0018e-15 |
| scale_w:0.5 | 40 | 0.000674411 | 7.52584e-15 |
| scale_w:2 | 40 | 0.00358237 | 7.52584e-15 |
| scale_w:3 | 40 | 0.0785888 | 7.52313e-15 |
| scale_x:0.333333333333 | 40 | 0.0428502 | 7.13521e-15 |
| scale_x:0.5 | 40 | 0.00419068 | 7.52584e-15 |
| scale_x:2 | 40 | 0.0311203 | 7.52584e-15 |
| scale_x:3 | 40 | 0.656422 | 7.46917e-15 |
| skewed | 40 | 0.196315 | 7.36081e-15 |
| subspace | 40 | 0.000305247 | 8.40261e-15 |

## Scope and assumptions

The active experiment is one seed of the standard d=20 linear task (Figures 2–4 and linear distribution shifts in Appendix B). Capacity/dimension sweeps, finite-data ablations, three-seed variance studies, and other function families have not been run.

The paper specifies architecture dimensions, training objective, optimizer, curriculum, and prompt distributions. GPT-2 details not explicitly stated in the paper are recorded in ../../PROTOCOL.md. This is an independent scientific implementation, not an exact reconstruction of an unpublished configuration.

For isotropic noiseless linear regression, the expected minimum-norm least-squares error is max(1-k/d, 0). Errors are divided by d; scaled-input/weight experiments additionally divide by scale squared. Noisy-query targets include independent observation noise, contributing an irreducible normalized error of 1/20.

All plots and numerical evaluation files are stored alongside the checkpoint-specific evaluations.
