"""Train logistic-regression heads on frozen features. Settings are chosen ONLY by
leave-species-out CV on train (+ val). Unseen/source-held-out/test are scored once at the end."""
import os, json, itertools, numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp

HERE = os.path.dirname(__file__); F = os.path.join(HERE, "features")
CLASSES = ["VL", "L", "M", "H"]
man = pd.read_csv("metadata/split_manifest.csv").set_index("image_id")["taxon_id"]

def load(backbones, sp):
    Xs = []
    for b in backbones:
        d = np.load(f"{F}/{b}_{sp}.npz"); X = d["X"]
        Xs.append(X / np.linalg.norm(X, axis=1, keepdims=True))
    ids = [f.rsplit(".", 1)[0] for f in d["files"]]
    return np.hstack(Xs), d["y"], np.array([man.get(i, "NA") for i in ids])

def fit(X, y, C):
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y)

def ba(y, p): return balanced_accuracy_score(y, p)

combos = [["dinov2s"], ["dinov2b"], ["dinov2s", "dinov2b"], ["clip"], ["dinov2s", "clip"]]
combos = [c for c in combos if all(os.path.exists(f"{F}/{b}_train.npz") for b in c)]
Cs = [0.1, 0.3, 1, 3, 10, 30]
rows = []
for bb in combos:
    Xtr, ytr, gtr = load(bb, "train"); Xva, yva, _ = load(bb, "val")
    for C in Cs:
        cv = []
        for a, b in GroupKFold(5).split(Xtr, ytr, gtr):          # leave-species-out
            cv.append(ba(ytr[b], fit(Xtr[a], ytr[a], C).predict(Xtr[b])))
        v = ba(yva, fit(Xtr, ytr, C).predict(Xva))
        rows.append(dict(backbones="+".join(bb), C=C, species_cv=np.mean(cv), val=v))
        print(rows[-1], flush=True)
sel = pd.DataFrame(rows); sel["score"] = sel.species_cv * 0.7 + sel.val * 0.3   # favour unseen-species CV
best = sel.sort_values("score").iloc[-1]; print("\nSELECTED:", dict(best))
bb = best.backbones.split("+"); C = float(best.C)

Xtr, ytr, _ = load(bb, "train"); Xva, yva, _ = load(bb, "val")
clf = fit(Xtr, ytr, C)
# temperature scaling on val
lv = clf.decision_function(Xva)
nll = lambda T: -np.mean(lv[np.arange(len(yva)), yva] / T - logsumexp(lv / T, axis=1))
T = float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)

def ece(p, y, n=10):
    conf, pred = p.max(1), p.argmax(1); e = 0
    for lo in np.linspace(0, 1, n, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / n)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)

res = dict(selected=dict(backbones=bb, C=C, T=T), sweep=sel.round(4).to_dict("records"))
for sp in ["val", "test", "unseen_species", "source_heldout"]:
    X, y, _ = load(bb, sp); p = softmax(clf.decision_function(X) / T, axis=1); pr = p.argmax(1)
    keep = p.max(1) >= 0.60
    res[sp] = dict(n=len(y), bal_acc=ba(y, pr), macro_f1=f1_score(y, pr, average="macro"), ece=ece(p, y),
                   confident_coverage=float(keep.mean()),
                   confident_bal_acc=ba(y[keep], pr[keep]) if keep.sum() > 10 else None,
                   confusion=confusion_matrix(y, pr).tolist())
    print(sp, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[sp].items() if k != "confusion"})
res["gaps"] = dict(unseen=res["test"]["bal_acc"] - res["unseen_species"]["bal_acc"],
                   source=res["test"]["bal_acc"] - res["source_heldout"]["bal_acc"])
print("gaps", res["gaps"])
json.dump(res, open(f"{HERE}/results.json", "w"), indent=2)
joblib.dump(dict(clf=clf, T=T, backbones=bb, classes=CLASSES), f"{HERE}/swams_head.joblib")
