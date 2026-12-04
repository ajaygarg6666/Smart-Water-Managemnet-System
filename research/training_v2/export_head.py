"""Export the trained sklearn head to plain numpy (no sklearn/joblib needed at inference)."""
import os, joblib, numpy as np
H = os.path.dirname(__file__)
d = joblib.load(f"{H}/swams_head.joblib")
assert d["backbones"] == ["dinov2b"], d["backbones"]
np.savez(f"{H}/swams_head.npz", W=d["clf"].coef_.astype("f"), b=d["clf"].intercept_.astype("f"),
         T=np.float32(d["T"]), classes=np.array(d["classes"]))
print("saved swams_head.npz  W", d["clf"].coef_.shape, " T =", round(float(d["T"]), 4))
