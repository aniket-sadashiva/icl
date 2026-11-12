# In-context learning experiments

[Garg et al. (2022) linear-regression reproduction](experiments/garg2022_linear/) contains the independent implementation, completed training runs, initialization experiments, raw evaluation errors, figures, logs, and checkpoints.

The input-initialization variant completed 500,000 updates and obtained normalized squared error **0.025635 at 20 examples** and **0.000523 at 40 examples**. The paper reports approximately 0.02 and 0.0006. This is one training seed; other function families and the paper's broader sweeps have not been reproduced.

Checkpoints use Git LFS. After cloning, run `git lfs install` and `git lfs pull`. See the experiment README for setup, data provenance, and reproduction commands.
