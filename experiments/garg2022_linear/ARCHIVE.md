# Archive provenance and reproduction limits

Packaged on November 11, 2026 from the completed Armada experiments.

## Included evidence

The original source/result root was `/scratch/aniketsadashiva/icl-paper-reproduction`. Supporting validation artifacts and runtime logs came from `/scratch/aniketsadashiva/tmp/icl-2208.01066`, now included under `results/validation_20261109/`. Original absolute paths and historical process IDs in JSON/logs are retained as provenance; they are not required locations on a new machine. Standalone evaluations should use the checkpoint path in the README. For milestone evaluations, the JSON's `checkpoint_step` identifies the archived `checkpoint_step_N.pt`, even where the original execution path says `checkpoint_latest.pt`.

The archive includes both complete 500k runs, every retained milestone checkpoint, initialization and component ablations, the 10k curriculum comparison, context/gradient probes, decoder parity, smoke evaluations, the full-context speed benchmark, and the earlier small learning diagnostics. The early `learning-diagnostic` and one-dimensional runs are sanity checks with their own configurations; they are not paper-level results. Earlier failures in validation logs are retained alongside the later passing test log.

The paper PDF/text remain referenced by URL and the recorded checksum in PROTOCOL.md. Cache directories, temporary test directories, runtime lock/PID files, and redundant tar bundles are omitted. No training corpus existed: prompts were generated online. Saved data consists of evaluation errors, numerical analyses, training logs, configs, environment metadata, and model/optimizer/RNG checkpoints.

## Packaging changes

Scientific model equations, task generators, optimizer/training loop, evaluation code, and analysis code are unchanged from the completed runs. Changes for a usable archive are:

- `icl/io.py` creates atomic temporary files beside their destinations, so saving works without the Armada scratch path and across mount layouts.
- `scripts/run_linear.sh` honors the caller's `TMPDIR`, with `/tmp` as the fallback.
- `scripts/run_input_default.py` accepts explicit source/output directories and derives its default repository path from its own location. New runs default to ignored `runs/` directories. Initialization, checkpoint validation, and continuation behavior are retained.
- The early `results/validation_20261109/check_learning.py` writes new diagnostic runs under `runs/` instead of its original scratch path.
- README/protocol/continuation notes describe completed results; the original investigation narrative is marked as historical. `final-reproduction-report.md` is a copy of the original full-run report to resolve its investigation link.
- Summary and archive-verification scripts, dependency records, hash manifests, and Git LFS tracking were added.

`SOURCE_MANIFEST.json` records hashes of the source/results snapshot before packaging changes. `CHECKPOINTS.json` records checkpoint hashes independently computed on Armada. `ARTIFACTS.json` records the final packaged files, excluding itself. The saved scientific result JSON/NPZ files and checkpoint payloads are preserved byte-for-byte.

## Validation

The packaged code was tested in an isolated directory on Armada on November 11:

- **18 tests passed in 144.25 seconds**, including the end-to-end learning and exact interrupted/resumed training tests. See [the test log](results/packaging_20261111/pytest.log).
- **42 evaluation archives, 6,112 means and 90% bootstrap intervals verified** against their saved per-prompt errors. All 312 files in the validation snapshot, including every checkpoint, passed SHA-256 verification. The final manifest additionally covers these validation logs and updated documentation. See [the integrity log](results/packaging_20261111/archive-verification.log).
- The portable continuation launcher passed preflight with the archived 10k model, optimizer, configuration, and RNG state.
- Re-evaluation of the improved final checkpoint at 20 and 40 examples reproduced **all per-prompt errors exactly**, for all four estimators and 1,280 prompts per context. See [the replay log](results/packaging_20261111/checkpoint-replay.log) and [comparison data](results/packaging_20261111/checkpoint_replay/comparison.json).
- Python syntax, JSON parsing, shell syntax, local documentation links, checkpoint hashes against the Armada inventory, and unchanged scientific source/result payloads were checked.

The original November 9 validation is documented in [VERIFICATION.md](VERIFICATION.md).

## Interpretation

At 40 examples, the improved run's normalized error of 0.000523 reaches the paper's reported approximate 0.0006 level. At 20 examples, its 0.025635 remains above the approximate 0.02 reference. This is a close single-seed reproduction of the main linear result, with a remaining 20-example gap. Distribution-shift and gradient outputs are included, but a quantitative reproduction of every plotted paper result has not been established.

Bootstrap intervals describe prompt-sampling variation. One backbone/training seed and one alternative input-projection seed were run; no training-seed confidence interval is available. Sparse, ReLU, and tree code/configs exist but their full experiments were not run. Capacity, dimension, curriculum, and finite-data sweeps from the paper remain outside the completed scope.

PyTorch checkpoint files are serialized project artifacts. Use them from this trusted repository; the loader explicitly permits optimizer/RNG state deserialization. Exact bitwise replay is not promised across devices, framework versions, or random generator implementations.
