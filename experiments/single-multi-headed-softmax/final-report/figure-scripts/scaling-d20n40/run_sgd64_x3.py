"""SGD at d = 64, N = 40 (seed 10) with 3x the training (72,000 updates), on armada's A100: in the 24,000-update GPU
sweep it was still on its plateau at the end (the user, 2026-12-07: "can you do this run as well"). The data seed leaves
100,000 updates per seed, so the first 24,000 updates see exactly the sweep run's prompts.
  python run_sgd64_x3.py <results folder>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scaling_d20 as S
from icl.softmax_conditioning import batchgrid as G
from icl.softmax_conditioning import batchtrain

j = G.job(G.PLAN["scaling"]["kappa"], "sgd", S.SETTINGS["sgd"], 10, "scaling", d=64, n=40)
j["source"] = batchtrain.identity(G.PLAN["training"])
assert j["steps"] == 24000 and j["data_stride"] >= 72000
j["steps"], j["id"] = 72000, j["id"] + "-steps72000"
root = Path(sys.argv[1]); (root / "runs").mkdir(parents=True, exist_ok=True); (root / "outcomes").mkdir(exist_ok=True)
print(S.run_one((j, str(root))), flush=True)
