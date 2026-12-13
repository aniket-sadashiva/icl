"""Muon appendix check (2026-12-12): signal-to-noise factor of the momentum filter before orthogonalization.

Plain momentum (the appendix): B_t = mu B_{t-1} + G_t, coefficients c_k = mu^k.
Nesterov (Keller Jordan's muon.py, used in our runs): M_t = mu M_{t-1} + (1-mu) G_t, update U_t = (1-mu) G_t + mu M_t,
so c_0 = 1 - mu^2 and c_k = (1-mu) mu^(k+1) for k >= 1.
For a filter c, the mean signal is sum(c) * Gbar and the noise variance per entry is sum(c^2) sigma_g^2 / B, so the SNR
gain over a single batch is sum(c) / sqrt(sum(c^2)). The appendix's Muon/Adam ratio is half of this gain.
Also checked by simulating the recursions on scalar noise.
"""
import numpy as np

for mu in (0.95, 0.6, 0.2):
    k = np.arange(4000)
    plain = mu ** k
    nest = np.where(k == 0, 1 - mu ** 2, (1 - mu) * mu ** (k + 1.0))
    gain = lambda c: c.sum() / np.sqrt((c ** 2).sum())
    rng = np.random.default_rng(1)
    g = 1.0 + rng.standard_normal(400_000)        # signal 1, noise 1 per step
    b = m = 0.0
    pb, pn = [], []
    for t, x in enumerate(g):
        b = mu * b + x
        m = mu * m + (1 - mu) * x
        if t > 2000:
            pb.append(b)
            pn.append((1 - mu) * x + mu * m)
    sim = lambda v: np.mean(v) / np.std(v)
    print(f"mu={mu}: plain gain {gain(plain):.3f} (closed form {np.sqrt((1 + mu) / (1 - mu)):.3f}, simulated {sim(pb):.3f}); "
          f"Nesterov gain {gain(nest):.3f} (simulated {sim(pn):.3f}); Muon/Adam factor plain {gain(plain) / 2:.2f}, "
          f"Nesterov {gain(nest) / 2:.2f}")
