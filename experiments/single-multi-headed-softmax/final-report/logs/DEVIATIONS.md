# Deviations from PROTOCOL.md

- 2026-12-11 15:45, E3 criterion A for SGD: the learned fraction averaged over the whole run instead of over the first
  4,000 updates. Reason: at d = 64 every SGD rate scores -0.001 over the first 4,000 updates (SGD has not started
  learning), so that window cannot rank the rates. The paper's tuning rule already makes this exception for SGD at
  kappa = 1 (whole_run_score in studies/softmax-batch-bracket/plan.json), so this keeps criterion A = the paper's rule.
  Adam and Muon keep the 4,000-update window.
- 2026-12-11 16:15, E3 confirmation added for Muon lr 0.01 on seeds 10-12 (not an A or B selection). Reason: on the
  tuning seed, Muon at 0.01 reaches every shared threshold (LF 0.2, 0.3, 0.4) sooner than Muon at any other rate and
  sooner than Adam at any rate, while A picks 0.03 (fast to 0.2, barely reaches 0.4) and B picks a slow rate (0.001).
  Without these runs the per-threshold best-against-best comparison would rest on one seed. Reported separately from
  the A and B selections.
- 2026-12-11 16:30, device for the unfinished runs: CPU instead of the A100. From about 15:51 another user's jobs held
  armada-fpga's A100 (armada's was taken since the previous day); our standing rule is to wait rather than share a GPU,
  so the GPU queue stopped starting runs. To finish today, the remaining runs moved to idle CPU nodes (Xeon Gold 6330,
  the hardware of the paper's kappa and batch-size runs):
  * E1: whole (point, seed) groups not finished on the GPU (d = 32, N = 20, N = 10, d = 64 at seeds 11 and 12), all
    three optimizers on CPU, so each comparison still shares prompts. The two d = 32 GPU runs of incomplete groups (Muon
    s12, Adam s11) are kept as extra data but not used in the three-seed points.
  * E3: the d = 64 learning-rate comparison now runs entirely on CPU (seeds 10-12, Adam 3e-4/1e-4/3e-5, Muon
    0.03/0.01/0.001, SGD 0.01/0.003) so every rate is paired within each seed. The five GPU confirmation runs that had
    finished are kept as extra data. The Muon 0.0003 extension (seed 501) also runs on CPU; the rest of the scan is GPU.
  The device changes the random prompt stream (CUDA and CPU generators differ), not the model, initial weights,
  training rule or evaluation, so CPU seeds are independent replicates of the same experiment.
