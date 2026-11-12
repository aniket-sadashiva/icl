# Paper-derived protocol and provenance

Only the arXiv paper and general PyTorch/GPT-2 API documentation were consulted. No author repository, code, checkpoint, or implementation-derived tutorial was fetched or inspected. The repository hyperlink visible on the paper's abstract page was not followed.

Paper: https://arxiv.org/abs/2208.01066v3
PDF downloaded from https://arxiv.org/pdf/2208.01066
SHA-256: `6a8c536e9e1cad4f5afb732f192b1df486f71ce4b878388da63dfbcb2d9fc7e2`

The PDF and extracted text were retained on Armada; this archive links to the paper instead of redistributing it. The completed scope is the standard linear-regression experiment. Other function-family samplers/configurations exist, but their experiments have not been run.

This protocol describes the original initialization. The second full run changes only input-adapter initialization to PyTorch Linear defaults (projection seed 9281), as recorded in [its experiment metadata](results/linear_input_default_seed0/EXPERIMENT.json). Both runs and the diagnostic controls are retained.

| Item | Implementation | Paper location |
|---|---|---|
| Inputs/functions | independent x,w ~ N(0,I_20), y=w^T x | Section 3 |
| Model | decoder only, width 256, 12 layers, 8 heads, dropout zero | Section 2; Appendix A.1 |
| Input representation | alternate x and (y,0,...,0); one shared learned projection | Appendix A.1 |
| Prediction | scalar at x position; labels strictly later in causal sequence | Appendix A.1 |
| Objective | raw MSE, averaged over prompts and every x position | Eq. 2; Appendix A.2 |
| Training | Adam, learning rate 1e-4, batch 64, 500,000 updates | Appendix A.2 |
| Curriculum | first five coordinates and 11 points; +1 coordinate/+2 points every 2,000 updates, capped at 20/41 | Appendix A.2 |
| Evaluation | k=0..40, 1,280 fresh prompts at each k; squared error /20 | Figure 2 |
| Uncertainty | 90% percentile bootstrap intervals, 1,000 resamples | Figure 2 |
| Baselines | SVD minimum-norm least squares; 3-NN; mean(x_i y_i) | Appendix A.3 |
| Shifts | covariance eigenvalues proportional to 1/i^2, random half-dimensional subspace, noisy labels, orthants, orthogonal queries, repeated inputs, input/weight scaling | Section 4; Appendix B.2 |
| Probes | cosine(query gradient, true/projected weight), fixed-prefix query-direction plots | Section 3.2, Figure 3 |

## Explicit assumptions where the paper does not specify an implementation choice

- GPT-2 conventions: pre-layer normalization (epsilon 1e-5), learned absolute positions, MLP expansion four, tanh-approximate GELU, biases in linear projections. Independent PyTorch implementation; no pretrained model or text tokenizer.
- Weight initialization: normal standard deviation 0.02, residual projection weights additionally divided by sqrt(2 * layers). Input/output projections use this same initialization. These projection initializations are not specified by the paper.
- Adam beta=(0.9,0.999), epsilon=1e-8, no weight decay or clipping. No learning-rate schedule. These are standard Adam defaults where the paper only says Adam.
- Default arithmetic is FP32 with full-precision matrix multiplication, without torch.compile. BF16 is an explicit configurable deviation and is not used in the active paper profile.
- Positional capacity is exactly twice the maximum number of prompt points (82 tokens for linear d=20). The paper does not state the positional table size.
- Zero-indexed steps 0..1999 use five dimensions; step 2000 first uses six.
- Evaluation seed 314159, distinct from training seed 0 and training data seed 10000. Prompts are fresh per k, paired across shifts where possible. Input transforms use independent random orthonormal bases per prompt.
- Skewed/subspace/orthogonal inputs preserve expected squared norm d, rather than forcing every sample to have exactly the same norm.
- Noisy outputs include noise on both in-context labels and the held-out query target, because Appendix B.2 says 'each prompt output'. Noise variance is d/20; the irreducible normalized noise floor is 0.05.
- Scaling losses divide by d * scale^2 to compare algorithm quality at each scale (Figure 9).
- At zero context the true projected weight is zero; its cosine is undefined and recorded as null.
- Query-direction visualizations use three independently sampled prefixes and 161 query distances. These plots test the same property as Figure 3, without matching its random examples.
- One independent training seed is active. Multiple-seed capacity/curriculum/finite-data ablations in Section 6 are outside the narrowed main-experiment run.

## Scientific acceptance

Correctness checks establish the data distribution, causal prefix dependence, no query-label leakage, least-squares risk, and exact interrupted/resumed CPU training. A small end-to-end fit must reduce error on unseen functions. These checks do not establish paper-level accuracy.

The final report separately records measured errors and the paper's Figure 2 values (~0.02 at k=20 and ~0.0006 at k=40). Training for 500,000 updates alone is not classified as empirical success. Save preliminary 10k/50k/100k/250k evaluations and full-budget evaluation, all using held-out prompts; compute all shifts and gradient analyses after full-budget training.

General framework references consulted:

- https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html
- https://huggingface.co/docs/transformers/model_doc/gpt2
