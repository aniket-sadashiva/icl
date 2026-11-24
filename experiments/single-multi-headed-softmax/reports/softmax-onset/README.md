# One-layer softmax onset: completed axes

The [study design](../../studies/softmax-onset/README.md) specifies the model,
data, tuning and Bayes-relative onset measure. All 30 one-seed pilot recipes
reached their planned 3,000 updates. All 117 main trajectories reached 12,000
updates without divergence. The shared GPU queue finished on 2026-11-23.

Pilot-selected learning rates were SGD 0.3, Adam 0.0003 and Muon 0.01. One
rate per optimizer was then reused over every dimension and context cell.
These rates were **not** separately retuned for each `(d,N)` pair.

| `d`, at `N=31` | SGD median onset | Adam median onset | Muon median onset |
|---:|---:|---:|---:|
| 4 | 1,300 | 100 | 200 |
| 8 | 2,100 | 200 | 200 |
| 16 | 3,700 | 300 | 200 |
| 32 | censored | censored | censored |
| 64 | censored | 4,900 | censored |
| 128 | censored | censored | censored |

An onset is the first of two consecutive 100-update evaluations at which the
model explains at least half the Bayes-available signal. “Censored” means no
median onset could be identified within 12,000 updates; it does not mean the
architecture cannot learn that cell. At `(d,N)=(8,31)`, all three seeds crossed
for each optimizer. At `d=32,N=31`, none did. Adam's `d=64` crossing after the
`d=32` failure is nonmonotone; a simple dimension scaling law is not supported
by this sweep alone. The globally selected learning rate may be poor at larger
dimensions, especially for SGD.

Across the context axis at `d=8`, SGD's median onset falls from 4,900 updates
at `N=11` to about 1,800 at `N>=47`. Adam and Muon reach onset in roughly
100–300 and 200 updates, respectively, for `N>=17`. At `N=7`, no optimizer
had a median crossing by 12,000. The three-seed crossing counts and final
errors for every cell are in [onset-summary.json](onset-summary.json).

Figures: [onset heatmap](onset-heatmap.png),
[onset versus dimension](onset-vs-d.png) and
[onset versus context](onset-vs-N.png). The heatmap shows the measured cross
of the two sweeps; light-gray cells were not trained, and gray cells had no
median onset by 12,000 updates. Triangles in the axis plots mark runs still below the
half-signal threshold at the budget. Lines stop at censored cells rather than
connecting across them.

The saved validation trajectories are in [loss curves versus dimension](loss-curves-vs-d.png)
and [loss curves versus context](loss-curves-vs-N.png). Each panel shows all
three optimizers at one `(d,N)` setting: thin lines are individual seeds and
thick lines are their pointwise median. The dashed line is the population
Bayes risk `max(1-N/d,0)` for noiseless Gaussian regression. The y-axis is
fresh-task MSE divided by `d`; the x-axis is linear through 100 updates and
logarithmic afterward. Panel-specific y limits preserve transient spikes,
including one seed's brief spike above 2 at `(d,N)=(8,63)`.

[Final MSE versus dimension](final-mse-vs-d.png) uses the last 12,000-update
checkpoint at `N=31`. The left panel shows raw query MSE; the right divides
by `d` so errors are comparable as target variance grows. Lines are the
three-seed medians, dots are individual seeds, and the dashed/dotted references
are the population Bayes and zero-predictor errors.

Rebuild the JSON and PNGs from saved evaluations without training:

```bash
ICL_ARTIFACT_ROOT=/absolute/shared/artifact/path \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -m icl.softmax_onset.analysis
```
