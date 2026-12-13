"""Hash of the study plan and every source file that affects a run's result (imports no torch)."""
import hashlib
from pathlib import Path

STUDY = Path(__file__).resolve().parents[3]
FILES = ("studies/softmax-conditioning/plan.json", "src/icl/softmax_conditioning/core.py",
         "src/icl/softmax_onset/model.py", "src/icl/softmax_onset/data.py", "src/icl/softmax_onset/train.py",
         "third_party/Muon/muon.py")


def source_identity():
    digest = hashlib.sha256()
    for name in FILES:
        digest.update(name.encode() + b"\0" + (STUDY / name).read_bytes() + b"\0")
    return digest.hexdigest()
