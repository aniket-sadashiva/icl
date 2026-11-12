# Full continuation of the improved ICL experiment

**Completed November 9, 2026 at 19:00 PST.** Training reached 500,000 updates, followed by all scheduled IID/shift evaluations and gradient/linearity analyses. Final normalized errors: 0.025635 at 20 examples and 0.000523 at 40 examples. See [the final report](../linear_input_default_seed0/REPORT.md). The launch notes below are retained as historical provenance.

Launched on Armada on November 9, 2026 at 2:46 PM PST, as PID **1378379**, detached from the SSH connection. The run resumes the improved checkpoint at step 10,000 and targets 500,000 total updates.

The source checkpoint was copied byte-for-byte and verified with SHA-256 `2ac8d5a1254eeb81c1dc4f8f35f6561638ce814e0a889d98fdcaff947a0254ee`. Preflight verified the initialization provenance, configuration, Adam state at step 10,000, and saved data/CPU/CUDA random-number states. Subsequent checkpoints retain the input-initialization variant and source hash.

The experiment uses the standard 12-layer model, dimension 20, batch 64, Adam at 1e-4, FP32, the original curriculum, and one training seed. Its input adapter began with PyTorch Linear defaults using projection seed 9281. The improved learned parameters are restored from the checkpoint when training resumes.

The pipeline evaluates held-out IID prompts at the standard milestones, then automatically runs all configured linear distribution shifts and gradient/linearity analyses after 500,000 updates. Checkpoints are saved every 10,000 updates. The report distinguishes completion of the training budget from agreement with the paper.

Armada paths:

- Results: `/scratch/aniketsadashiva/icl-paper-reproduction/results/linear_input_default_seed0`
- Runtime log: `/scratch/aniketsadashiva/tmp/icl-2208.01066/input_default_pipeline.log`
- Launcher: `/scratch/aniketsadashiva/icl-paper-reproduction/scripts/run_input_default.py`
- Live progress: `training/status.json` within the results directory
- Pipeline status: `suite_status.json` within the results directory
- Comparison report: `REPORT.md` within the results directory
- Provenance: `EXPERIMENT.json` within the results directory

Expected runtime is approximately **4–5 hours** based on the original full-context A100 run, subject to host load. Early curriculum timing estimates can be optimistic because later prompts are longer. Full reproduction remains unverified until the final evaluation completes.

The original experiment and the diagnostic 10,000-step source checkpoint remain available for comparison. See [the investigation](INVESTIGATION.md) for the measurements supporting this continuation.
