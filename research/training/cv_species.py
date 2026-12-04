"""
SWaMS India — Species-grouped cross-validation (experiment harness)

Why this exists
---------------
The original evaluation held out ONE set of 11 species. With so few species a
single bad species moves the score by several points, so differences between
model versions cannot be trusted. This harness measures generalisation to
unseen species K times (every eligible species is "unseen" exactly once) and
repeats training over several seeds, so results come with a spread.

It does NOT modify any existing file or result. All output goes to
./experiments/ (created on demand). Existing checkpoints are never touched.

Sub-commands (run from the package root)
----------------------------------------
  python training/cv_species.py plan      # build fold assignment + leakage checks (no training)
  python training/cv_species.py run --exp E0_baseline --folds 0 1 2 3 4 --seeds 42 43 44
  python training/cv_species.py run --exp E0_baseline --dry-run   # 1 forward pass, no training
  python training/cv_species.py summarize --exp E0_baseline

Design
------
* Pool        : every non-rejected image of the "main" pool (iNaturalist/GBIF),
                including the images the original pipeline dropped only for
                class balancing (balancing is redone per fold).
* Fixed splits: within each species, (species, observer) groups are assigned
                70/15/15 to train/val/test ONCE (same as data_pipeline.py logic),
                so a photographer never appears in two splits.
* Folds       : species with >= 25 images AND HIGH_CONFIDENCE labels are dealt
                into K folds, stratified by water class. Species in fold f are
                removed from train/val/test and become that fold's
                "heldout_species" test. Non-eligible species stay in training.
* External    : the Wikimedia "source_heldout" pool is never trained on and is
                scored in every run.
* Recipe      : identical to the original (config.yaml: MobileNetV2, Stage 1 + 2,
                Adam, CosineAnnealing, CrossEntropy, same augmentation).
                Early stopping uses the known-species val set, exactly as before.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "metadata"
EXP_ROOT = ROOT / "experiments"
CLASSES = ["H", "L", "M", "VL"]               # index order used by the trained model
MIN_TAXON_IMAGES = 25
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
BALANCE_TOLERANCE = 1.10                       # same as data_pipeline.py
PLAN_SEED = 42


# ═════════════════════════════════════════════════════════════
# PLAN  (pure pandas — no torch needed)
# ═════════════════════════════════════════════════════════════

def _assign_groups(tdf: pd.DataFrame, rng: random.Random) -> dict:
    """Largest-first greedy assignment of (taxon, observer) groups to splits."""
    groups = [(g, len(gd)) for g, gd in tdf.groupby("split_group")]
    rng.shuffle(groups)
    total = len(tdf)
    goal = {k: total * r for k, r in SPLIT_RATIOS.items()}
    have = {k: 0 for k in goal}
    out = {}
    for g, n in sorted(groups, key=lambda x: -x[1]):
        s = max(goal, key=lambda k: goal[k] - have[k])
        out[g] = s
        have[s] += n
    return out


def _balance_train(train_df: pd.DataFrame, rng: random.Random) -> set:
    """Return the set of image_ids kept after class balancing (trim largest taxa first)."""
    counts = train_df["class"].value_counts()
    cap = max(int(counts.min()), int(counts.min() * BALANCE_TOLERANCE))
    keep = set()
    for c in CLASSES:
        sub = train_df[train_df["class"] == c]
        per_taxon = sub.groupby("taxon_id").size().to_dict()
        while sum(per_taxon.values()) > cap:
            per_taxon[max(per_taxon, key=per_taxon.get)] -= 1
        for t, n in per_taxon.items():
            ids = sub.loc[sub["taxon_id"] == t, "image_id"].tolist()
            rng.shuffle(ids)
            keep.update(ids[:n])
    return keep


def build_plan(k: int, plan_seed: int = PLAN_SEED) -> pd.DataFrame:
    m = pd.read_csv(META / "image_manifest.csv", dtype=str, low_memory=False).fillna("")
    cat = pd.read_csv(META / "species_catalog.csv", dtype=str)
    conf = cat.set_index("taxon_id")["classification_confidence"].to_dict()

    m = m[m["quality_status"] != "REJECTED"].copy()
    m["observer"] = m["observer"].where(m["observer"] != "", m["image_id"])
    m["split_group"] = m["taxon_id"] + "|" + m["observer"]
    m["confidence"] = m["taxon_id"].map(conf).fillna("UNKNOWN")

    main = m[m["pool"] == "main"].copy()
    ext = m[m["pool"] == "source_heldout"].copy()
    rng = random.Random(plan_seed)

    # fixed base split, per taxon, group level
    main["base_split"] = ""
    for tid, tdf in main.groupby("taxon_id"):
        assign = _assign_groups(tdf, rng)
        main.loc[tdf.index, "base_split"] = tdf["split_group"].map(assign)
    ext["base_split"] = "external"

    # taxon -> fold (stratified by class, eligible taxa only)
    tx = main.groupby("taxon_id").agg(n=("image_id", "size"), cls=("class", "first"),
                                      conf=("confidence", "first"))
    eligible = tx[(tx["n"] >= MIN_TAXON_IMAGES) & (tx["conf"] == "HIGH_CONFIDENCE")]
    fold_of, offset = {}, 0
    for c in CLASSES:
        ids = sorted(eligible.index[eligible["cls"] == c])
        rng.shuffle(ids)
        for i, t in enumerate(ids):
            fold_of[t] = (i + offset) % k
        offset += len(ids)                       # rotate so folds stay similar in size
    main["heldout_fold"] = main["taxon_id"].map(fold_of).fillna(-1).astype(int)
    ext["heldout_fold"] = -1

    plan = pd.concat([main, ext], ignore_index=True)

    # per-fold balanced training subset
    for f in range(k):
        tr = main[(main["heldout_fold"] != f) & (main["base_split"] == "train")]
        keep = _balance_train(tr, random.Random(plan_seed * 1000 + f))
        plan[f"train_keep_fold{f}"] = plan["image_id"].isin(keep)

    cols = ["image_id", "filepath", "class", "taxon_id", "confidence", "split_group", "observer",
            "source_platform", "country", "pool", "sha256", "base_split", "heldout_fold"] \
        + [f"train_keep_fold{f}" for f in range(k)]
    return plan[cols]


def fold_roles(plan: pd.DataFrame, f: int) -> dict:
    """image_id masks for each role in fold f."""
    held = plan["heldout_fold"] == f
    return {
        "train": (~held) & (plan["base_split"] == "train") & plan[f"train_keep_fold{f}"],
        "val": (~held) & (plan["base_split"] == "val"),
        "test": (~held) & (plan["base_split"] == "test"),
        "heldout_species": held,
        "source_heldout": plan["base_split"] == "external",
    }


def check_plan(plan: pd.DataFrame, k: int) -> bool:
    ok = True
    print(f"\nPool: {int((plan.pool == 'main').sum())} main images, "
          f"{int((plan.pool == 'source_heldout').sum())} external (Wikimedia) images")
    missing = [p for p in plan["filepath"] if not (ROOT / p).exists()]
    print(f"Image files missing on disk: {len(missing)}")
    ok &= not missing

    tx = plan[plan.pool == "main"].groupby("taxon_id").agg(cls=("class", "first"),
                                                         fold=("heldout_fold", "first"))
    print("\nHeld-out species per fold (taxon counts by class):")
    print(pd.crosstab(tx["fold"], tx["cls"]).reindex(columns=CLASSES, fill_value=0).to_string())
    print("  (fold -1 = species never held out: <25 images or MEDIUM confidence)")

    for f in range(k):
        roles = fold_roles(plan, f)
        sets = {r: plan[mask] for r, mask in roles.items()}
        print(f"\n── Fold {f} ──")
        rows = []
        for r, d in sets.items():
            vc = d["class"].value_counts().reindex(CLASSES, fill_value=0)
            rows.append({"role": r, "n": len(d), "species": d.taxon_id.nunique(), **vc.to_dict()})
        print(pd.DataFrame(rows).to_string(index=False))

        tr_t, va_t, te_t = (set(sets[s].taxon_id) for s in ("train", "val", "test"))
        held_t = set(sets["heldout_species"].taxon_id)
        leak_species = held_t & (tr_t | va_t | te_t)
        spans = plan[roles["train"] | roles["val"] | roles["test"]] \
            .assign(role=lambda d: np.select([roles["train"][d.index], roles["val"][d.index]],
                                             ["train", "val"], "test")) \
            .groupby("split_group")["role"].nunique()
        n_group = int((spans > 1).sum())
        seen = plan[roles["train"] | roles["val"] | roles["test"]]
        tr_h = set(sets["train"]["sha256"])
        n_sha = len(tr_h & (set(sets["heldout_species"]["sha256"]) | set(sets["source_heldout"]["sha256"])
                            | set(sets["val"]["sha256"]) | set(sets["test"]["sha256"])))
        n_cls_missing = [c for c in CLASSES if (sets["heldout_species"]["class"] == c).sum() == 0]
        print(f"  held-out species also in train/val/test : {len(leak_species)}")
        print(f"  (species,observer) groups spanning >1 split: {n_group}")
        print(f"  identical files shared train vs other roles: {n_sha}")
        print(f"  classes with NO held-out species in this fold: {n_cls_missing or 'none'}")
        ok &= not leak_species and n_group == 0 and n_sha == 0
    print("\nPLAN CHECKS:", "PASS" if ok else "FAIL")
    return ok


def cmd_plan(a):
    plan = build_plan(a.k)
    ok = check_plan(plan, a.k)
    out = EXP_ROOT / "plans"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"cv_plan_k{a.k}_seed{PLAN_SEED}.csv"
    if path.exists() and not a.overwrite_plan:
        old = pd.read_csv(path, dtype=str)
        same = old["image_id"].tolist() == plan["image_id"].tolist() and \
            old["heldout_fold"].tolist() == plan["heldout_fold"].astype(str).tolist()
        print(f"\nPlan file already exists: {path}\n  identical to freshly built plan: {same}"
              "\n  (not overwritten; pass --overwrite-plan to replace)")
    else:
        plan.to_csv(path, index=False)
        print(f"\nPlan written: {path}")
    return 0 if ok else 1


# ═════════════════════════════════════════════════════════════
# RUN  (needs torch)
# ═════════════════════════════════════════════════════════════

def _ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mk = (conf > lo) & (conf <= hi)
        if mk.any():
            e += mk.mean() * abs((pred[mk] == labels[mk]).mean() - conf[mk].mean())
    return float(e)


def _fit_temperature(probs: np.ndarray, labels: np.ndarray) -> float:
    import torch
    logits = torch.log(torch.tensor(probs).clamp_min(1e-8))
    y = torch.tensor(labels)
    T = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([T], lr=0.05, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / T.clamp_min(0.05), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(T.clamp_min(0.05).item())


def _scores(res: dict, taxa: list, T=None) -> dict:
    labels = np.array(res["all_labels"])
    preds = np.array(res["all_preds"])
    probs = np.array(res["all_probs"], dtype=np.float64)
    cm = np.array(res["confusion_matrix"])
    recall = {CLASSES[i]: float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None for i in range(4)}
    per_taxon = {}
    for t in sorted(set(taxa)):
        mk = np.array([x == t for x in taxa])
        per_taxon[t] = {"n": int(mk.sum()), "acc": float((preds[mk] == labels[mk]).mean())}
    out = {
        "n": int(len(labels)),
        "balanced_accuracy": float(res["balanced_accuracy"]),
        "macro_f1": float(res["macro_f1"]),
        "accuracy": float(res["accuracy"]),
        "recall": recall,
        "confusion_matrix": cm.tolist(),
        "ece_raw": _ece(probs, labels),
        "per_taxon": per_taxon,
    }
    if T is not None:
        p = np.exp(np.log(np.clip(probs, 1e-8, 1)) / T)
        p /= p.sum(1, keepdims=True)
        out["ece_after_T"] = _ece(p, labels)
    return out


class ListDS:
    """Map-style dataset over manifest rows. Module-level so Windows DataLoader
    workers (spawn) can pickle it."""

    def __init__(self, df, transform, cls_idx):
        self.paths = [str(ROOT / p) for p in df["filepath"]]
        self.y = [cls_idx[c] for c in df["class"]]
        self.taxa = df["taxon_id"].tolist()
        self.t = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.paths[i]) as im:
            return self.t(im.convert("RGB")), self.y[i]


def cmd_run(a):
    sys.path.insert(0, str(ROOT / "training"))
    import torch
    import torch.nn as nn
    import yaml
    from torch.utils.data import DataLoader
    import train_mobilenetv2 as tm          # existing code, reused unchanged

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    plan_path = EXP_ROOT / "plans" / f"cv_plan_k{a.k}_seed{PLAN_SEED}.csv"
    if not plan_path.exists():
        print(f"Plan not found: {plan_path}\nRun: python training/cv_species.py plan")
        return 1
    plan = pd.read_csv(plan_path, dtype={"heldout_fold": int}, low_memory=False)
    for f in range(a.k):
        plan[f"train_keep_fold{f}"] = plan[f"train_keep_fold{f}"].astype(str) == "True"

    exp_dir = EXP_ROOT / a.exp
    if exp_dir.resolve() == (ROOT / "training" / "checkpoints").resolve():
        print("Refusing to write into the original checkpoints folder.")
        return 1

    cls_idx = {c: i for i, c in enumerate(CLASSES)}
    assert cfg["dataset"]["class_to_idx"] == cls_idx, "class order differs from config.yaml"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    bs = cfg["training"]["stage1"]["batch_size"]
    nw = cfg["training"]["num_workers"]

    def loader(ds, train, seed):
        g = torch.Generator().manual_seed(seed)
        return DataLoader(ds, batch_size=bs, shuffle=train, drop_last=train,
                          num_workers=nw, generator=g if train else None)

    for f in a.folds:
        roles = fold_roles(plan, f)
        dfs = {r: plan[mask] for r, mask in roles.items()}
        for seed in a.seeds:
            tag = f"fold{f}_seed{seed}"
            result_path = exp_dir / f"{tag}.json"
            if result_path.exists():
                print(f"[skip] {tag}: result already exists ({result_path.name})")
                continue
            print(f"\n{'=' * 60}\n{a.exp} | {tag}\n{'=' * 60}")
            tm.set_seed(seed)
            dsets = {
                "train": ListDS(dfs["train"], tm.get_transforms(cfg, "train"), cls_idx),
                **{r: ListDS(dfs[r], tm.get_transforms(cfg, "val"), cls_idx)
                   for r in ("val", "test", "heldout_species", "source_heldout")},
            }
            print({r: len(d) for r, d in dsets.items()})
            train_loader = loader(dsets["train"], True, seed)
            eval_loaders = {r: loader(d, False, seed) for r, d in dsets.items() if r != "train"}

            model = tm.SWaMSMobileNetV2(num_classes=4, pretrained=cfg["model"]["pretrained"],
                                        dropout_rate=cfg["model"]["dropout_rate"]).to(device)
            if a.dry_run:
                x, y = next(iter(train_loader))
                model.eval()
                with torch.no_grad():
                    out = model(x.to(device))
                print(f"[dry-run] batch {tuple(x.shape)} -> logits {tuple(out.shape)}; "
                      f"labels {y[:8].tolist()}. No training, nothing saved.")
                return 0

            ckpt_dir = exp_dir / "_ckpt" / tag
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.freeze_backbone()
            model = tm.train_stage(1, model, train_loader, eval_loaders["val"], cfg, device, ckpt_dir)
            model.unfreeze_top_layers(from_layer=cfg["training"]["stage2"]["unfreeze_from_layer"])
            model = tm.train_stage(2, model, train_loader, eval_loaders["val"], cfg, device, ckpt_dir)

            crit = nn.CrossEntropyLoss()
            raw = {r: tm.evaluate(model, l, crit, device) for r, l in eval_loaders.items()}
            T = _fit_temperature(np.array(raw["val"]["all_probs"], dtype=np.float64),
                                 np.array(raw["val"]["all_labels"]))
            result = {"exp": a.exp, "fold": f, "seed": seed, "temperature": T,
                      "heldout_taxa": sorted(set(dfs["heldout_species"].taxon_id)),
                      "n_train": len(dsets["train"]),
                      "stage1_history": json.load(open(ckpt_dir / "stage1_history.json")),
                      "stage2_history": json.load(open(ckpt_dir / "stage2_history.json"))}
            for r in eval_loaders:
                result[r] = _scores(raw[r], dsets[r].taxa, T)
            torch.save(model.state_dict(), exp_dir / f"{tag}_model.pt")
            result_path.write_text(json.dumps(result, indent=2))
            # keep only the final weights (the per-epoch .pth files are ~22 MB each)
            for p in ckpt_dir.glob("*.pth"):
                p.unlink()
            print(f"[done] {tag}: heldout_species bal.acc "
                  f"{result['heldout_species']['balanced_accuracy']:.3f} | "
                  f"source_heldout {result['source_heldout']['balanced_accuracy']:.3f} | "
                  f"test {result['test']['balanced_accuracy']:.3f}")
    return 0


# ═════════════════════════════════════════════════════════════
# SUMMARIZE
# ═════════════════════════════════════════════════════════════

def cmd_summarize(a):
    exp_dir = EXP_ROOT / a.exp
    files = sorted(exp_dir.glob("fold*_seed*.json"))
    if not files:
        print(f"No results in {exp_dir}")
        return 1
    R = [json.loads(p.read_text()) for p in files]
    sets = ["test", "heldout_species", "source_heldout"]
    print(f"{a.exp}: {len(R)} runs  (folds {sorted({r['fold'] for r in R})}, "
          f"seeds {sorted({r['seed'] for r in R})})\n")

    def agg(metric_fn):
        # average over seeds first (training noise), then report spread across folds
        by_fold = {}
        for r in R:
            by_fold.setdefault(r["fold"], []).append(metric_fn(r))
        vals = [np.nanmean(v) for v in by_fold.values()]
        return float(np.mean(vals)), float(np.std(vals)), len(vals)

    seed_sd = {}
    for s in sets:
        for fld in {r["fold"] for r in R}:
            v = [r[s]["balanced_accuracy"] for r in R if r["fold"] == fld]
            if len(v) > 1:
                seed_sd.setdefault(s, []).append(np.std(v))

    rows = []
    for s in sets:
        m, sd, n = agg(lambda r: r[s]["balanced_accuracy"])
        row = {"set": s, "bal_acc_mean": round(m, 3), "sd_across_folds": round(sd, 3),
               "sd_across_seeds": round(float(np.mean(seed_sd[s])), 3) if s in seed_sd else None,
               "ECE_after_T": round(agg(lambda r: r[s]["ece_after_T"])[0], 3)}
        for c in CLASSES:
            row[f"recall_{c}"] = round(agg(lambda r: r[s]["recall"][c] if r[s]["recall"][c] is not None else np.nan)[0], 3)
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    tx = {}
    for r in R:
        for t, v in r["heldout_species"]["per_taxon"].items():
            tx.setdefault(t, []).append(v["acc"])
    per_tax = pd.DataFrame({"taxon_id": list(tx), "acc_mean": [np.mean(v) for v in tx.values()],
                            "n_runs": [len(v) for v in tx.values()]})
    cat = pd.read_csv(META / "species_catalog.csv", dtype=str).set_index("taxon_id")
    per_tax["class"] = per_tax.taxon_id.map(cat["swams_class"])
    per_tax["name"] = per_tax.taxon_id.map(cat["accepted_botanical_name"])
    per_tax = per_tax.sort_values("acc_mean")
    print("\nHeld-out species accuracy, hardest first:")
    print(per_tax.round(3).to_string(index=False))

    table.to_csv(exp_dir / "summary.csv", index=False)
    per_tax.to_csv(exp_dir / "per_species_heldout.csv", index=False)
    print(f"\nWritten: {exp_dir / 'summary.csv'}, {exp_dir / 'per_species_heldout.csv'}")
    return 0


# ═════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--overwrite-plan", action="store_true")
    p.set_defaults(fn=cmd_plan)
    r = sub.add_parser("run")
    r.add_argument("--exp", required=True)
    r.add_argument("--k", type=int, default=5)
    r.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    r.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    r.add_argument("--config", default=str(ROOT / "training" / "config.yaml"))
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("summarize")
    s.add_argument("--exp", required=True)
    s.set_defaults(fn=cmd_summarize)
    a = ap.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
