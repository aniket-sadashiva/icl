# Garg et al. (2022): independent linear-regression reproduction

Code and experimental evidence for [What Can Transformers Learn In-Context? A Case Study of Simple Function Classes](https://arxiv.org/abs/2208.01066v3). The implementation was derived from the paper and general framework documentation, without accessing the authors' code or checkpoints.

Both standard **d=20, seed=0, 500,000-update** runs completed on Armada on November 9, 2026. The improved run's final evaluation finished at 19:00 PST. The architecture is a 9,504,257-parameter causal transformer with 12 layers, width 256, eight heads, and 82 token positions. Training used FP32, batch size 64, Adam at 1e-4, and the paper's dimension/context curriculum.

## Results

Normalized squared error on 1,280 held-out prompts at each context length:

| Run | 20 examples (90% bootstrap CI) | 40 examples (90% bootstrap CI) |
|---|---:|---:|
| Original projection initialization | 0.376393 (0.350483–0.401642) | 0.350941 (0.323868–0.382196) |
| Default input projection initialization | 0.025635 (0.020928–0.031306) | 0.000523 (0.000486–0.000567) |
| Paper, approximate reported values | 0.02 | 0.0006 |

The improved run reaches the paper's reported accuracy level at 40 examples; the 20-example error remains about 28% above the reported value. This supports a close reproduction of the main linear result at one seed, not reproduction of the entire paper. Confidence intervals here quantify held-out prompt variability, not variability across training seeds.

Only the numeric input adapter's initialization changed: PyTorch `Linear(20, 256)` defaults using projection seed 9281, instead of normal weights with standard deviation 0.02 and zero bias. Backbone initialization, output projection, optimizer, training data seed, curriculum, and total update budget were retained. The improved run continued its 10k diagnostic checkpoint with model, Adam, and random-number states restored.

## Experiment index

| Directory | Contents |
|---|---|
| [icl/](icl/) | Model, synthetic samplers, baselines, training, evaluation, analysis, and reporting |
| [configs/](configs/) | Main linear configuration and unrun sparse/ReLU/tree profiles |
| [tests/](tests/) | Scientific correctness, resume, and end-to-end learning tests |
| [results/linear_seed0/](results/linear_seed0/REPORT.md) | Original initialization: full training, five IID milestones, 14 final shifts, gradient/linearity analyses |
| [results/linear_input_default_seed0/](results/linear_input_default_seed0/REPORT.md) | Improved initialization: same full suite and checkpoint provenance |
| [results/investigation_20261109/](results/investigation_20261109/INVESTIGATION.md) | Context/gradient probes, decoder parity, initialization/component ablations, and the 10k curriculum comparison |
| [results/validation_20261109/](results/validation_20261109/) | Initial learning diagnostics, benchmark, smoke evaluations, test logs, and full pipeline logs |

Each full run retains checkpoints at 10k, 50k, 100k, 250k, and 500k, plus the final `checkpoint_latest.pt`. The five fixed-dimension initialization variants and the improved 10k source checkpoint are also included. Duplicate checkpoints have identical LFS object hashes.

[PROTOCOL.md](PROTOCOL.md) records paper-to-code mapping and assumptions. [ARCHIVE.md](ARCHIVE.md) describes packaging changes, original paths, integrity checks, and limits. [VERIFICATION.md](VERIFICATION.md) records validation evidence. [results/summary.csv](results/summary.csv) provides milestone comparisons in a compact table.

## Setup

From the repository root, retrieve the checkpoints with [Git LFS](https://git-lfs.com/):

```bash
git lfs install
git lfs pull
cd experiments/garg2022_linear
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-recorded.txt
python -m pip install --no-deps -e .
```

The recorded environment was Python 3.11.5, PyTorch 2.9.1+cu128 / CUDA 12.8, and an NVIDIA A100 80 GB. The requirements file pins the directly used package versions; it is not a complete operating-system or transitive dependency lock. Install the matching CUDA build of PyTorch for closest replay. CPU evaluation works, but CPU and CUDA random streams/kernels can differ. `transformers` is used only for the decoder parity diagnostic.

To inspect code and small result files without downloading checkpoints, clone with `GIT_LFS_SKIP_SMUDGE=1`. Fetch the improved final model alone with:

```bash
git lfs pull --include='experiments/garg2022_linear/results/linear_input_default_seed0/training/checkpoint_latest.pt'
```

## Re-evaluate the archived improved checkpoint

Run from this experiment directory. Use `runs/` for new outputs; it is ignored by Git.

```bash
python -m icl.evaluate \
  --checkpoint results/linear_input_default_seed0/training/checkpoint_latest.pt \
  --output runs/improved_evaluation --shifts all
python -m icl.analyze \
  --checkpoint results/linear_input_default_seed0/training/checkpoint_latest.pt \
  --output runs/improved_analysis
```

Evaluation defaults reproduce the recorded 1,280 prompts, batch size 64, seed 314159, 1,000 bootstrap resamples, and all context lengths. For a small CPU check, add `--device cpu --contexts 0 20 40 --prompts 64 --bootstrap 100 --shifts iid` to the evaluation command.

## Repeat training

Original initialization, from scratch:

```bash
bash scripts/run_linear.sh --output runs/original_seed0
```

Improved initialization, continuing the included 10k checkpoint:

```bash
python scripts/run_input_default.py --output runs/input_default_seed0
```

To repeat the improved initialization from step zero, first regenerate the diagnostic checkpoint, then continue it:

```bash
python results/investigation_20261109/curriculum_init_probe.py \
  --repo "$PWD" --output "$PWD/runs/input_default_10k"
python scripts/run_input_default.py \
  --source runs/input_default_10k --output runs/input_default_from_scratch
```

The diagnostic command compares against the included original 10k checkpoint. The continuation validates the initialization tag, configuration, optimizer step, and RNG state before starting; `--prepare-only` performs this preflight without further training. Repeating a continuation command resumes its existing output. Full training took approximately 4–5 hours per run on the recorded A100.

## Repeat the initialization investigation

```bash
mkdir -p runs
python results/investigation_20261109/initialization_ablation.py \
  --repo "$PWD" --output runs/initialization_d5 --steps 4000
python results/investigation_20261109/initialization_components.py \
  --repo "$PWD" --output runs/initialization_components_d5 \
  --steps 2000 --variants scale_only bias_only
python results/investigation_20261109/check_gpt2_parity.py \
  --repo "$PWD" --output runs/gpt2_parity.json
python results/investigation_20261109/audit_checkpoint.py \
  --repo "$PWD" \
  --checkpoint results/linear_seed0/training/checkpoint_latest.pt \
  --output runs/checkpoint_probe.json
python results/investigation_20261109/probe_context.py \
  --repo "$PWD" --output runs/context_probe.json
```

The context probe intentionally reads the archived original final model. These diagnostics use CUDA except for the float64 decoder parity comparison.

## Data and integrity

Training prompts are generated online from Gaussian inputs and independently sampled function weights. There is no downloaded training corpus or saved copy of every training example. [icl/tasks.py](icl/tasks.py), configs, seeds, checkpoint RNG states, and training logs specify the data-generating procedure. Exact replay depends on the recorded software, device, batch size, and random generator implementation.

Every `*_errors.npz` contains per-prompt **normalized squared errors**, with keys such as `transformer__k20` and `least_squares__k20`. Corresponding JSON files contain means, bootstrap intervals, seeds, normalization/configuration metadata, and checkpoint steps. Input vectors and labels for each held-out prompt were not separately saved. Training logs report raw MSE averaged over every prediction position, which is a different metric from the held-out query error.

```bash
python scripts/verify_archive.py
python scripts/verify_archive.py --checkpoints
python -m pytest -q -p no:cacheprovider
```

The archive verifier checks file hashes and recomputes evaluation means and bootstrap intervals from the saved per-prompt errors. `--checkpoints` also verifies all downloaded LFS payloads. The archive contains one training seed, initialization diagnostics, and the linear shift suite. It does not establish multi-seed agreement or reproduce the sparse-linear, ReLU, tree, capacity, or finite-data experiments.
