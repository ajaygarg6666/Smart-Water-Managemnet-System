"""Cheap tricks for unseen-species generalisation. Selection by leave-species-out CV on train only."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "training_v2")
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score as ba
import os; os.chdir("."); 
exec(open("training_v2/train_classifier.py").read().split("combos =")[0])   # reuse load()
bb = sys.argv[1].split("+")
Xtr, ytr, gtr = load(bb, "train"); Xva, yva, _ = load(bb, "val")
def sw(y, g):   # species-balanced AND class-balanced weights: each species equal, each class equal total
    w = np.zeros(len(y))
    for gg in np.unique(g): w[g == gg] = 1 / (g == gg).sum()
    for c in np.unique(y): w[y == c] *= 1 / w[y == c].sum()
    return w / w.mean()
cands = {}
for C in [0.03, 0.1, 0.3, 1, 3]:
    cands[f"LR C={C}"] = (lambda C=C: make_pipeline(StandardScaler(), LogisticRegression(C=C/100, max_iter=3000, class_weight="balanced")), False)
    cands[f"LR+spw C={C}"] = (lambda C=C: LogisticRegression(C=C, max_iter=3000), True)
    cands[f"PCA64+LR C={C}"] = (lambda C=C: make_pipeline(PCA(64), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")), False)
for C in [0.3, 1, 3]:
    cands[f"SVM-rbf C={C}"] = (lambda C=C: SVC(C=C, kernel="rbf", class_weight="balanced"), False)
rows = []
for name, (mk, use_w) in cands.items():
    cv = []
    for a, b in GroupKFold(5).split(Xtr, ytr, gtr):
        m = mk(); w = sw(ytr[a], gtr[a]) if use_w else None
        m.fit(Xtr[a], ytr[a], **({"sample_weight": w} if use_w else {})); cv.append(ba(ytr[b], m.predict(Xtr[b])))
    m = mk(); m.fit(Xtr, ytr, **({"sample_weight": sw(ytr, gtr)} if use_w else {}))
    rows.append((name, np.mean(cv), ba(yva, m.predict(Xva)))); print(rows[-1], flush=True)
print(pd.DataFrame(rows, columns=["cand", "species_cv", "val"]).sort_values("species_cv").tail(6))
