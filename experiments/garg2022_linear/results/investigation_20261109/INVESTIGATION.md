# ICL training investigation — November 9, 2026

**Archive update, November 11:** the continuation subsequently finished at 500,000 updates. Its final errors are 0.025635 at 20 examples and 0.000523 at 40 examples. See [the completed continuation report](../linear_input_default_seed0/REPORT.md). The investigation below records the earlier evidence and decisions at their original time.

The completed reproduction has a strong preference for early context positions. Controlled experiments identify the small input-projection weight scale as a substantial contributor to poor early learning. Changing input initialization improves held-out error by 40.4× at 10,000 updates under the original curriculum. These findings identify a useful intervention; they do not yet establish that changing initialization reproduces the full 20-dimensional result.

The original run completed all 500,000 updates and its evaluation/analysis pipeline. Its final normalized squared errors are 0.376393 at 20 examples and 0.350941 at 40 examples. The corresponding paper values are approximately 0.02 and 0.0006. See [the paper's Figure 2](https://arxiv.org/html/2208.01066v3#S3.F2) and [the completed run report](final-reproduction-report.md).

![Measured failure pattern and initialization comparison](findings.png)

**The model uses early examples much more effectively than later ones.** Independently generated NumPy prompts reproduce the poor accuracy, so the result does not depend on using the training sampler for evaluation. With a query that exactly repeats a context input, the model should be able to use that example's supplied label. Instead, changing which position is repeated produces a sharp boundary:

| Repeated example position, counting from 1 | Normalized error |
|---:|---:|
| 1 | 0.033965 |
| 6 | 0.026631 |
| 11 | 0.012835 |
| 12 | 0.007324 |
| 13 | 0.282070 |
| 14 | 0.286445 |
| 21 | 0.301667 |
| 40 | 0.276480 |

These measurements use 1,024 fresh prompts, 40 context examples, and the final checkpoint. The average RMS sensitivity of predictions to labels is 0.3402 for examples 1–12 and 0.04359 for examples 13–40, a factor of 7.8. Randomizing labels in the first 12 positions raises error from 0.3326 to 1.9091; randomizing the remaining 28 raises it to 0.4609. Later examples still have an effect, but much less than early examples. Several attention heads concentrate on early absolute label positions. Attention weights alone do not prove an algorithmic mechanism; the perturbations and repeated-input measurements provide the stronger evidence.

The query gradients have nonzero responses across all 20 dimensions, rather than a block of ignored late coordinates. Merely rescaling output predictions barely changes the error. The query's own label has exactly zero influence in the gradient probe. See [checkpoint probes](checkpoint_probe.json) and [context probes](context_probe.json).

**The decoder equations passed a reference comparison.** I copied identical weights into our implementation and the installed Hugging Face GPT-2, then compared forward results and input/label gradients on a full-length prompt. Maximum differences were 1.11e-16, 2.78e-17, and 2.39e-18, respectively. This check used a three-layer configuration on CPU in float64, with Hugging Face's eager attention and our PyTorch SDPA. It checks the block equations, head layout, causal masking, positions, and output alignment. It is not an exhaustive test of every GPU kernel. No pretrained weights or paper-author implementation were used. See [parity results](gpt2_parity.json) and [the parity script](check_gpt2_parity.py).

**Input initialization changes learning substantially.** The existing model initializes all linear projections, including the numeric input adapter, with normal weights of standard deviation 0.02 and zero biases. That is an assumption in the project protocol; the paper specifies learned input/output projections but does not specify their initialization. PyTorch's default input layer initializes weights and biases uniformly within ±1/sqrt(20), giving weight standard deviation approximately 0.1291. See [Appendix A.1](https://arxiv.org/html/2208.01066v3#A1.SS1) and [PyTorch 2.9 Linear documentation](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html).

I trained three copies of the standard 12-layer, width-256 model on the same batches, starting from the same transformer backbone. Only the indicated adapter initialization differed. The diagnostic kept five active dimensions and 11 prompt points, while retaining the original 20-dimensional input slots and full positional capacity. Adam, batch size 64, learning rate 1e-4, and FP32 were unchanged. Evaluation used 512 fixed held-out prompts.

| Initialization | Query error at 2,000 updates | Query error at 4,000 updates |
|---|---:|---:|
| Original | 0.824723 | 0.830798 |
| Default input initialization only | 0.122400 | 0.038481 |
| Default input and output initialization | 0.278810 | 0.072624 |

Changing input initialization alone improves the 4,000-step result by approximately 21.6×. The unchanged control reproduces the original run's first 2,000 steps of training loss within 8.6e-7 after matching the averaging windows. This validates that the comparison reproduces the original slow-learning behavior. See [ablation measurements](initialization_d5/results.json) and [the experiment script](initialization_ablation.py).

**Weight scale is a demonstrated contributor.** A second matched-data experiment changes only one part of the original input layer. The scale-only variant multiplies the existing weight matrix by approximately 6.455, retaining its directions and zero bias; its standard deviation then matches the default Linear initialization. The bias-only variant retains the original small weights and inserts the default layer's random bias.

| Input-layer change | Held-out query error at 2,000 updates, fixed d=5 |
|---|---:|
| None, original control | 0.824723 |
| Weight scale only | 0.090956 |
| Bias only | 0.897449 |
| Full default input initialization | 0.122400 |

Increasing weight scale alone improves this result by 9.1×. Changing the bias alone does not help in this experiment. This isolates a weight-scale effect without changing the initial weight directions. See [component results](initialization_components_d5/results.json).

**The improvement also survives the original curriculum.** A separate 10,000-update run changes only input-layer initialization to Linear defaults, retaining the original backbone seed, data seed, Adam settings, and curriculum. It is compared against the original saved 10,000-step checkpoint on identical fresh prompts. At this point in the schedule, the model has trained through nine active dimensions and 19 prompt points; the comparison therefore evaluates nine active dimensions and 18 examples, normalized by nine.

| Initialization | Query error at 10,000 updates, d=9 and 18 examples |
|---|---:|
| Original | 0.799116 |
| Default input initialization | 0.019777 |

The error is 40.4× lower. The original checkpoint's prediction gradient is dominated by the first two labels; the modified checkpoint has substantial sensitivity across roughly the first 14 labels. This connects the initialization change to broader use of context at an early training milestone. It does not show that every position is used equally. See [curriculum comparison](curriculum_input_default_10k/comparison.json), [experiment metadata](curriculum_input_default_10k/EXPERIMENT.json), and [the script](curriculum_init_probe.py).

![Initialization validation under the original curriculum and component controls](initialization_validation.png)

One plausible explanation is that the small original input weights give absolute positional embeddings too much influence during early curriculum learning, encouraging dependence on particular positions. The relative positional contribution is about 6.455 times larger in RMS terms with the original small weights than with default-scale input weights. The complete mechanistic explanation remains a hypothesis. The experiments establish the early weight-scale effect, broader context use after the initialization change, and the original final positional failure; they do not establish the full long-run causal chain.

The next full-budget candidate should initialize the numerical input adapter separately from the GPT-2 backbone. The completed 10,000-step candidate checkpoint is retained in `curriculum_input_default_10k/checkpoint_latest.pt` and includes a `diagnostic_variant` provenance field. It has stopped at the diagnostic limit. A new full-budget run or continuation should retain that provenance, evaluate at dimension 20, and compare 20/40-example errors before being called a successful reproduction. Changing the output projection has not shown an advantage in the short comparison.

Update, November 9 at 2:46 PM PST: the user authorized full continuation. A verified copy of that source checkpoint is now being continued in `results/linear_input_default_seed0`, with automatic final evaluations. See [continuation details](CONTINUATION.md).

All production source files and original scientific results were preserved. Diagnostic code, JSON, plots, and separate experimental checkpoints are under `/scratch/aniketsadashiva/icl-paper-reproduction/results/investigation_20261109` on Armada. This local directory contains the scripts and small review artifacts. The five-dimensional experiment is one training seed, not a multi-seed or full-budget reproduction. A promising early learning curve must still be validated at dimension 20 and 500,000 updates before claiming success.
