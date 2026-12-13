"""Robustness of the floor-relative result to the analysis choices: gap fraction, inclusion cutoff, and floor
(theoretical linear-attention optimum vs each direction's empirical late error, the lower of Adam's and Muon's)."""
import json, statistics, sys
import numpy as np
data = json.load(open(sys.argv[1])); runs = list(data["runs"].values())
D, N, B = 20, 40, 64
def spectrum(k):
    lam = float(k) ** (-np.arange(D) / (D - 1)); return lam * D / lam.sum()
def cross(x, e, level):
    h = e <= level
    return next((x[i] for i in range(len(x) - 1) if h[i] and h[i + 1]), None)
curves = {}
for r in runs:
    x = np.array(r["examples"], float) / B
    curves[(r["kappa"], r["optimizer"], r["seed"])] = (x, np.array(r["direction_error"], float))
emp = {}
for k in (1, 10, 100):
    late = {o: np.median([c[1][c[0] >= c[0][-1] * .9].mean(0) for (kk, oo, s), c in curves.items() if kk == k and oo == o], axis=0) for o in ("adam", "muon")}
    emp[k] = np.minimum(late["adam"], late["muon"])
def summary(frac, cutoff, floor_kind):
    out = {}
    for k in (1, 10, 100):
        lam = spectrum(k); theo = (D + lam) / ((N + 1) * lam + D)
        fl = theo if floor_kind == "theory" else emp[k]
        js = [j for j in range(D) if theo[j] <= cutoff]
        t = {}
        for o in ("adam", "muon"):
            per_seed = []
            for (kk, oo, s), (x, e) in curves.items():
                if kk != k or oo != o: continue
                times = [cross(x, e[:, j], e[0, j] - frac * (e[0, j] - fl[j])) for j in js]
                per_seed.append(None if any(v is None for v in times) else max(times))
            got = [v for v in per_seed if v is not None]
            t[o] = statistics.median(got) if len(got) >= 2 else None
        out[k] = (t["adam"] / t["muon"]) if t["adam"] and t["muon"] else None
    return out
print("Adam ÷ Muon, time until every included direction has closed the given fraction of its gap")
print(f"{'gap closed':>10} {'directions included':>28} {'floor':>9} | k=1   k=10  k=100")
for floor_kind in ("theory", "empirical"):
    for cutoff, label in ((0.5, "floor ≤ 0.5 (strictly learnable)"), (0.6, "floor ≤ 0.6"), (0.7, "floor ≤ 0.7 (as plotted)")):
        for frac in (0.3, 0.5, 0.8):
            s = summary(frac, cutoff, floor_kind)
            f = lambda v: "  -  " if v is None else f"{v:5.1f}"
            print(f"{int(frac*100):>9}% {label:>28} {floor_kind:>9} | {f(s[1])} {f(s[10])} {f(s[100])}")
# per-direction view without any summary: Adam/Muon half-gap ratio for directions binned by variance, pooled over kappa
print("\nAdam ÷ Muon half-gap time by direction strength (theory floor), pooled over κ and seeds (median, n):")
bins = [(2.0, 9), (1.0, 2.0), (0.6, 1.0), (0.35, 0.6), (0.2, 0.35)]
for lo, hi in bins:
    ratios = []
    for k in (1, 10, 100):
        lam = spectrum(k); theo = (D + lam) / ((N + 1) * lam + D)
        for j in range(D):
            if not (lo <= lam[j] < hi) or theo[j] > 0.7: continue
            for s in (601, 602, 603):
                xa, ea = curves[(k, "adam", s)]; xm, em = curves[(k, "muon", s)]
                ta = cross(xa, ea[:, j], ea[0, j] - .5 * (ea[0, j] - theo[j])); tm = cross(xm, em[:, j], em[0, j] - .5 * (em[0, j] - theo[j]))
                if ta and tm: ratios.append(ta / tm)
    print(f"  variance {lo:>4}-{hi:<4}: median {statistics.median(ratios):.2f}, Muon faster in {sum(r > 1 for r in ratios)}/{len(ratios)} direction-seed pairs, slower in {sum(r < 1 for r in ratios)}")
