# Final report: code and summary results

This folder has the code and summary results behind the final report, "Optimizer Choice and the Emergence of In-Context Learning in Softmax Attention". It covers:

- the three-seed dimension and context sweeps;
- the d = 64 learning-rate retune;
- the read-in/read-out control;
- the cost and timing measurements;
- the per-direction figure;
- the appendix checks.

The training code is the `icl.softmax_conditioning` package in `../src/icl/softmax_conditioning/`. Its tests are in `../tests/`, and the study plans are in `../studies/softmax-*`.

Raw run folders are not included (about 350 MB of per-run curves). The summaries computed from them are in `results/analysis/`.

## Layout

| Path | What it is |
|---|---|
| `PROTOCOL.md` | Plan of the final-revision experiments (E1-E5), written before the runs |
| `RESULTS.md` | What the runs found |
| `logs/` | Launch log (`LAUNCHES.md`), deviations from the plan (`DEVIATIONS.md`), and analysis and run logs |
| `scripts/` | Run, analysis, figure and check scripts of the final revision (see below) |
| `results/analysis/` | Sweep onsets (`sweep_points.json`), retune tables, read-in/out control, cost, and SNR and Nesterov checks |
| `results/timing/` | Per-update timing on the A100 and on CPU |
| `figures/` | Report figures. `report-style/scaling_onset_3seeds.pdf` is the combined Fig. 2 (dimension and context sweeps); the figure folders hold their own `PROVENANCE.md` |
| `figure-scripts/` | Earlier figure and sweep scripts the report's figures were first drawn with (Dec 6-7) |

## Scripts

### Runs

| Script | Purpose |
|---|---|
| `gpu_runs.py` | Seeds 11-12 of the sweeps (E1); d = 64 learning-rate scan and confirmation (E3) |
| `cpu_runs.py` | The same jobs on CPU. Used when both A100s were taken by other users' jobs; see `logs/DEVIATIONS.md` |
| `hybrid_control.py` | Adam with Muon's read-in/read-out settings (E4) |
| `timing.py` | Cost per update of each optimizer (E5) |
| `launch_*.sh` | The launch commands that were used. They contain absolute paths from the original machines |

### Analysis

`analyze.py` has these subcommands: `e3select`, `sweeps`, `hybrid`, `fig5`, `cost`.

### Figures

| Script | Figure |
|---|---|
| `make_scaling_side_by_side.py` | Combined Fig. 2: (a) onset against d at N = 40, (b) onset against N at d = 20 |
| `make_report_scaling_3seeds.py` | The two sweep figures drawn separately, plus the shared-threshold figure |
| `fig5_relabel.py` | Per-direction (floor-relative) figure |

### Checks

| Script | What it checks |
|---|---|
| `sweep_exponents.py` | Power-law exponents of the dimension sweep |
| `snr_check.py` | Monte Carlo check of the Adam gradient signal-to-noise argument |
| `nesterov_factor.py` | Signal-to-noise factor of Muon's Nesterov momentum filter |

Each script's docstring gives its exact command line.

To redraw the combined figure:

```bash
python -I scripts/make_scaling_side_by_side.py results/analysis/sweep_points.json <output folder>
```

## Settings

The model is one softmax attention layer with eight heads and width 256, with no biases. The task is isotropic Gaussian linear regression.

The default setting:

- d = 20 and N = 40;
- batch 64 and κ = 1;
- seeds 10-12;
- learning rates Adam 3e-4, Muon 0.03 (Nesterov momentum) and SGD 0.01.
