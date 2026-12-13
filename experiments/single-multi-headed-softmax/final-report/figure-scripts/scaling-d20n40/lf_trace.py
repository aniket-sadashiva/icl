import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if "learned_fraction" in l]
for frac in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
    r = rows[min(int(frac * len(rows)), len(rows) - 1)]
    print("update %6d: learned fraction %+.3f" % (r["step"], r["learned_fraction"]))
