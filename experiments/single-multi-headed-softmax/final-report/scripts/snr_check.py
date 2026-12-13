"""Check of the Adam crossover argument in the appendix (2026-12-12).

The appendix takes the per-prompt variance of the gradient on a diagonal entry u = (U_h)_ii to fall as 1/N, which gives
SNR_U^2 ∝ BN/d. This script measures that variance by Monte Carlo in the same first-order setting the appendix uses:
isotropic Gaussian inputs, w ~ N(0, I_d), uniform attention p = 1/(N+1) (small logits), value weights a_h = 0 so that
O_k = m_h y_k for context tokens and O_q = 0 for the query, and a prediction still near zero (error ≈ -y_q).

Per prompt (dropping the common factor m_h / (d sqrt(d_k))):
    G = y_q * (1/(N+1)) * [ sum_{k<=N} (y_k - f) x_ki x_qi + (0 - f) x_qi^2 ],   f = (1/(N+1)) sum_{k<=N} y_k
Its mean is kappa_N = N^2/(N+1)^2 (the appendix's g_U). Hand calculation of the variance (dominant terms):
    Var G ≈ d + 7 + (d^2 + 5d + 12)/N,
so the variance does not vanish as N grows: the query factor y_q x_qi does not average over the context.

    python -I snr_check.py > ../results/analysis/snr_check.txt
"""
import numpy as np

rng = np.random.default_rng(20261212)
PROMPTS = 200_000
print("d  N     mean(G)  kappa_N   Var(G)    hand formula   N*Var/d   B*mean^2/Var at B=64   64/(d+7+(d^2+5d+12)/N)")
for d in (4, 8, 16, 20, 32, 64):
    for n in (10, 20, 40, 80, 160, 1000):
        s1 = s2 = 0.0
        CHUNK = max(250, min(20_000, int(1.5e7 / (n * d))))
        for _ in range(-(-PROMPTS // CHUNK)):
            w = rng.standard_normal((CHUNK, d))
            x = rng.standard_normal((CHUNK, n, d))
            xq = rng.standard_normal((CHUNK, d))
            y = np.einsum("bkd,bd->bk", x, w)
            yq = np.einsum("bd,bd->b", xq, w)
            f = y.sum(1) / (n + 1)
            i = 0                                   # any coordinate; inputs are isotropic
            inner = ((y - f[:, None]) * x[:, :, i]).sum(1) * xq[:, i] - f * xq[:, i] ** 2
            g = yq * inner / (n + 1)
            s1 += g.sum()
            s2 += (g * g).sum()
        total = CHUNK * (-(-PROMPTS // CHUNK))
        mean = s1 / total
        var = s2 / total - mean ** 2
        hand = d + 7 + (d * d + 5 * d + 12) / n
        kappa = n * n / (n + 1) ** 2
        print(f"{d:<3}{n:<6}{mean:8.3f}  {kappa:7.3f}  {var:8.2f}  {hand:12.2f}  {n * var / d:9.1f}  "
              f"{64 * mean ** 2 / var:18.2f}  {64 / hand:22.2f}")
