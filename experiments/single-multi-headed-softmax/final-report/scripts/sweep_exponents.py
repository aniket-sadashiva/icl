"""Power-law exponents of the three-seed dimension sweep (2026-12-12): least-squares slope of log(onset) on log(d)
over d = 4..64 for the medians of results/analysis/sweep_points.json, at the relative onset and at learned fraction 0.2,
plus the rise from d = 4 to 64.   python -I sweep_exponents.py results/analysis/sweep_points.json"""
import json, sys
import numpy as np
ORIGINAL = {"adam": 3e-4, "muon": 0.03, "sgd": 0.01}
pts = [p for p in json.load(open(sys.argv[1]))["points"] if p["axis"] == "d" and p["lr"] == ORIGINAL[p["opt"]]]
for key in ("relative", "0.2"):
    for opt in ("muon", "sgd", "adam"):
        rows = sorted((p["d"], (p["relative"] if key == "relative" else p["absolute"][key])["median"]) for p in pts if p["opt"] == opt)
        d, m = np.array(rows, float).T
        slope = np.polyfit(np.log(d), np.log(m), 1)[0]
        print(f"{key:>8} {opt:>4}: d^{slope:.2f}, rise d=4->64 {m[-1] / m[0]:.1f}x  ({', '.join(f'{int(x)}:{int(y)}' for x, y in rows)})")
