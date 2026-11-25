# Onset scaling data for the dimension and context figures

This folder contains the per-seed measurements behind `dimension_onset.png`
and `context_onset.png`, plus every completed SGD batch-sweep evaluation
history. It does not contain checkpoints or launch any training.

## Data

- `onset_runs.csv`: 234 rows. These are 156 SGD runs at batch sizes
  **128, 256, 512, and 1024**, plus 39 Adam and 39 Muon runs at batch 128.
  Each optimizer has three seeds at each of the 13 distinct `(d,N)` settings.
  Blank onset fields mean no qualifying crossing was observed.
- `sgd_histories.zip`: the original `metrics.jsonl` evaluation trajectory for
  each of the 156 SGD runs, named by `run_id`. The histories include learned
  fraction, normalized MSE, step, and processed prompts; they are sufficient
  to recompute the SGD onset table. There are no model weights in this ZIP.
- Adam and Muon per-seed relative onsets and late learned levels come from
  the repo's existing `experiments/softmax_conditioning/data/scaling_followup.json`
  at source commit `a3005c4`. Their final MSE and absolute half-signal onset
  come from the adjacent `scaling_summary.json`. The exported values are in
  `onset_runs.csv`; the original source JSON remains in the parent experiment.
- SGD histories and recipes came from Nandan's completed
  `reports/softmax-batch-sweep/summary.json` and `artifacts/runs/<run_id>/metrics.jsonl`.
  The training learning rate was 0.3 for every SGD batch. Each run had 12,000
  updates, fresh Gaussian prompts, and one eight-head softmax-attention layer.

## Onset convention

For each run, take the median learned fraction over its last 1,000 updates.
If that late level is below 0.05, leave relative onset blank. Otherwise,
relative onset is the first of two consecutive evaluations at or above half
that run's late level. Adam and Muon were evaluated every 10 updates; the
SGD batch sweep was evaluated every 100 updates. Additional early SGD
diagnostic evaluations are retained in the history ZIP but excluded from the
100-update onset grid. Thus onset time resolution differs by optimizer.

The figures use **SGD batch 512**, Adam batch 128, and Muon batch 128. A dot
is the median across the three seeds; whiskers show their minimum and maximum.
A setting needs at least two observed seed onsets to receive a dot. No missing
point is plotted as zero or as a censored triangle. All four SGD batch sizes
remain available in the CSV and history ZIP for other analyses.

The dimension figure fits one amplitude in `m*=A sqrt(d)` to the five SGD
medians at `N=31` and `d=4,8,16,32,64`. The context figure fits one amplitude
in `m*=A/kappa_N`, `kappa_N=(N/(N+1))^2`, to the eight SGD medians at `d=8`.
Both amplitudes minimize squared log-onset error. `fit_summary.json` records
the fitted values and context-fit error. These are in-sample comparisons over
the plotted settings; they do not establish universal scaling laws.

## Reproduce

With Python, NumPy and Matplotlib installed, regenerate both figures and
their fits from the committed table:

```bash
python experiments/softmax_conditioning/onset_scaling_handoff/plot.py
```

To rebuild `onset_runs.csv` and `sgd_histories.zip` from Nandan's original
workspace, including its shared artifacts, run:

```bash
python experiments/softmax_conditioning/onset_scaling_handoff/build_data.py \
  --icl-root /absolute/path/to/ICL
```
