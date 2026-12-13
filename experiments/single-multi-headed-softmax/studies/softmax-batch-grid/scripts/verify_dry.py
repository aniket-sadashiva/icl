"""Independent checks on a finished batch-grid dry run (one host's local results)."""
import json
from pathlib import Path
from icl.softmax_conditioning import batchgrid as G
from icl.softmax_conditioning import batchtrain as T

ident = T.identity(G.PLAN["training"])
for k in G.PLAN["conditions"]:
    for opt in G.OPTIMIZERS:
        if not G.mine(k, opt):
            continue
        grid = G.tuning(k, opt)
        outs = [G.outcome(j["id"]) for j in grid]
        assert all(o and o["source"] == ident for o in outs), "every tuning run finished with this code"
        pts = {j["batch_size"]: [r["examples"] for r in G.metrics(j["id"])] for j in grid}
        assert len({tuple(v) for v in pts.values()}) == 1, f"evaluation points differ across batch sizes: {pts}"
        for j, o in zip(grid, outs):
            assert o["steps"] == G.PLAN["training"]["examples"] // j["batch_size"] and o["examples"] == G.PLAN["training"]["examples"]
            assert (G.ROOT / "runs" / j["id"] / "heartbeat").exists() and not (G.ROOT / "runs" / j["id"] / "final.pt").exists()
        w, issue = G.winner(k, opt)
        scores = {j["id"]: G.score(G.metrics(j["id"])) for j, o in zip(grid, outs) if G.usable(o, j)}
        assert G.score(G.metrics(w["id"])) == max(v for v in scores.values() if v is not None)
        conf = G.confirmations(k, opt, w)
        for c in conf:
            o = G.outcome(c["id"])
            assert o["status"] == "completed" and G.setting_of(c) == G.setting_of(w)
            assert "heldout" in o and len(o["per_direction"]) == 20 and (G.ROOT / "runs" / c["id"] / "train_loss.npy").exists()
            rows = G.metrics(c["id"])
            assert all(len(r["direction_error"]) == 20 for r in rows if "learned_fraction" in r), "probe at every evaluation"
        print(f"ok k{k:g} {opt}: {len(grid)} tuning runs, pick {G.setting_of(w)} score {G.score(G.metrics(w['id'])):.4f}, {len(conf)} confirmations")
if G.sweeps_mine():
    sweep = G.scaling_jobs()
    for j in sweep:
        o = G.outcome(j["id"])
        w = G.winner(G.PLAN["scaling"]["kappa"], j["optimizer"])[0]
        assert o["status"] == "completed" and G.setting_of(j) == G.setting_of(w)
        assert sorted(o["heldout"]) and len(o["per_direction"]) == j["d"], (j["id"], len(o["per_direction"]))
        assert f"correct@{j['N']}" in o["heldout"], sorted(o["heldout"])
    print(f"ok sweeps: {len(sweep)} runs, each with the kappa = 1 pick, held-out tests at its own N")
print("all dry-run checks passed on", G.q.HOST)
