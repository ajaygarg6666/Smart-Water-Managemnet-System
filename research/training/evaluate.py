"""
SWaMS India — MobileNetV2 Evaluation Script
============================================
Comprehensive evaluation including:
  - Standard test metrics (accuracy, balanced accuracy, macro F1, etc.)
  - Per-class metrics
  - Confusion matrix
  - Confidence distribution analysis
  - Calibration (Expected Calibration Error)
  - Grad-CAM explainability samples
  - Unseen-species test (if split available)
  - Source-held-out test (if split available)
  - Bias analysis report

IMPORTANT:
    This model predicts VL/L/M/H + confidence only.
    It is NOT an irrigation volume predictor.
    VL/L/M/H is a qualitative prior for the SWaMS irrigation controller.
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import json
import yaml
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Grad-CAM utilities (pure PyTorch implementation)
import cv2
from PIL import Image


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────
# GRAD-CAM IMPLEMENTATION
# ─────────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    
    Selvaraju et al. (2017). Grad-CAM: Visual Explanations from Deep Networks
    via Gradient-based Localization. ICCV 2017.
    DOI: 10.1109/ICCV.2017.74
    
    Use to verify model attends to plant morphology (leaves, canopy,
    branches), NOT to background (soil, walls, pots, watermarks).
    """

    def __init__(self, model: nn.Module, target_layer: str) -> None:
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        target = self.model
        for attr in self.target_layer.split("."):
            if attr.isdigit() and isinstance(target, (nn.Sequential, nn.ModuleList)):
                target = target[int(attr)]
            else:
                target = getattr(target, attr)

        def forward_hook(module, inputs, output):
            self.activations = output.detach()
            if output.requires_grad:
                output.register_hook(lambda g: setattr(self, "gradients", g.detach()))

        target.register_forward_hook(forward_hook)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Generate Grad-CAM heatmap."""
        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1
        output.backward(gradient=one_hot)

        pooled_gradients = self.gradients.mean(dim=[0, 2, 3])
        activations = self.activations.squeeze(0)

        for i, weight in enumerate(pooled_gradients):
            activations[i] *= weight

        heatmap = activations.mean(dim=0).cpu().numpy()
        heatmap = np.maximum(heatmap, 0)
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        return heatmap


def overlay_gradcam(
    image_path: str,
    heatmap: np.ndarray,
    output_path: str,
    alpha: float = 0.5,
) -> None:
    """Overlay Grad-CAM heatmap on original image and save."""
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    superimposed = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)
    cv2.imwrite(output_path, superimposed)


# ─────────────────────────────────────────────────────────────
# CALIBRATION (Temperature Scaling)
# ─────────────────────────────────────────────────────────────

class TemperatureScaling(nn.Module):
    """
    Post-hoc calibration via temperature scaling.
    
    A single learnable temperature parameter T is optimized on the
    validation set to calibrate confidence estimates.
    After calibration, confidence output is more reliable for the
    SWaMS downstream irrigation decision system.
    """

    def __init__(self) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def calibrate(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        device: torch.device,
        max_iter: int = 100,
    ) -> float:
        """Optimize temperature on validation set."""
        logits_list = []
        labels_list = []
        model.eval()
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                logits_list.append(model(inputs).cpu())
                labels_list.append(labels)

        logits_all = torch.cat(logits_list)
        labels_all = torch.cat(labels_list)

        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=max_iter)
        nll = nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            scaled_logits = logits_all / self.temperature
            loss = nll(scaled_logits, labels_all)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self.temperature.item()


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)

    for lower, upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lower) & (confidences <= upper)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = (predictions[mask] == labels[mask]).mean()
        ece += mask.sum() * abs(bin_acc - bin_conf)

    return float(ece / len(labels))


# ─────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_with_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 4,
) -> Dict:
    """Full evaluation with probabilities for calibration analysis."""
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = (all_preds == all_labels).mean()

    per_class_recall = []
    for c in range(num_classes):
        mask = all_labels == c
        if mask.sum() > 0:
            per_class_recall.append((all_preds[mask] == c).mean())
    balanced_accuracy = np.mean(per_class_recall)

    per_class_metrics = {}
    for c in range(num_classes):
        tp = ((all_preds == c) & (all_labels == c)).sum()
        fp = ((all_preds == c) & (all_labels != c)).sum()
        fn = ((all_preds != c) & (all_labels == c)).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
               if (precision + recall) > 0 else 0.0)
        per_class_metrics[c] = {"precision": float(precision),
                                 "recall": float(recall),
                                 "f1": float(f1)}

    macro_precision = np.mean([m["precision"] for m in per_class_metrics.values()])
    macro_recall = np.mean([m["recall"] for m in per_class_metrics.values()])
    macro_f1 = np.mean([m["f1"] for m in per_class_metrics.values()])

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for p, l in zip(all_preds, all_labels):
        cm[l][p] += 1

    ece = expected_calibration_error(all_probs, all_labels)

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "ece": ece,
        "all_probs": all_probs,
        "all_preds": all_preds,
        "all_labels": all_labels,
    }


def print_report(
    metrics: Dict,
    idx_to_class: Dict[int, str],
    title: str = "Evaluation Results",
) -> None:
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")
    print(f"  Accuracy:            {metrics['accuracy']:.4f}")
    print(f"  Balanced Accuracy:   {metrics['balanced_accuracy']:.4f}  ← primary metric")
    print(f"  Macro Precision:     {metrics['macro_precision']:.4f}")
    print(f"  Macro Recall:        {metrics['macro_recall']:.4f}")
    print(f"  Macro F1:            {metrics['macro_f1']:.4f}")
    print(f"  ECE (calibration):   {metrics['ece']:.4f}  (lower = better calibrated)")
    print(f"\n  Per-Class Results:")
    print(f"  {'Class':<8} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print(f"  {'─'*42}")
    for idx, class_name in idx_to_class.items():
        m = metrics["per_class"][idx]
        print(f"  {class_name:<8} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f}")
    print(f"\n  Confusion Matrix (rows=actual, cols=predicted):")
    class_order = [idx_to_class[i] for i in range(len(idx_to_class))]
    print(f"  {'':>4}  " + "  ".join(f"{c:>6}" for c in class_order))
    for i, row in enumerate(metrics["confusion_matrix"]):
        print(f"  {class_order[i]:>4}  " + "  ".join(f"{v:>6}" for v in row))


def plot_confusion_matrix(
    cm: List[List[int]],
    class_names: List[str],
    output_path: str,
    title: str = "Confusion Matrix",
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_arr = np.array(cm)
    im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    thresh = cm_arr.max() / 2.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(j, i, format(cm_arr[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm_arr[i, j] > thresh else "black")
    ax.set_ylabel("Actual class")
    ax.set_xlabel("Predicted class")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Confusion matrix plot saved: {output_path}")


def plot_confidence_distribution(
    probs: np.ndarray,
    labels: np.ndarray,
    idx_to_class: Dict[int, str],
    output_path: str,
) -> None:
    """Plot confidence histogram per class."""
    n_classes = len(idx_to_class)
    fig, axes = plt.subplots(1, n_classes, figsize=(4 * n_classes, 4))
    for c in range(n_classes):
        mask = labels == c
        if mask.sum() == 0:
            continue
        confidences = probs[mask].max(axis=1)
        axes[c].hist(confidences, bins=20, color="steelblue", edgecolor="white")
        axes[c].set_title(f"Class: {idx_to_class[c]}")
        axes[c].set_xlabel("Confidence")
        axes[c].set_ylabel("Count")
        axes[c].axvline(x=0.60, color="red", linestyle="--",
                        label="Uncertainty threshold")
        axes[c].legend(fontsize=7)
    plt.suptitle("Confidence Distribution by True Class", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confidence distribution saved: {output_path}")


# ─────────────────────────────────────────────────────────────
# EXTRA EVALUATION HELPERS
# ─────────────────────────────────────────────────────────────

from torch.utils.data import Dataset


class FolderSet(Dataset):
    """dataset/<split>/<CLASS>/*.jpg -> (tensor, label_idx). Labels follow the TRAIN class_to_idx
    so that pools with a missing class folder still map correctly."""

    def __init__(self, root, class_to_idx, transform):
        self.items, self.transform = [], transform
        for cls, idx in class_to_idx.items():
            d = Path(root) / cls
            if d.exists():
                self.items += [(f, idx) for f in sorted(d.glob("*.jpg"))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, y = self.items[i]
        return self.transform(Image.open(f).convert("RGB")), y


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    L, Y = [], []
    for x, y in loader:
        L.append(model(x.to(device)).cpu())
        Y.append(y)
    return torch.cat(L), torch.cat(Y)


def metrics_from_probs(probs, labels, num_classes=4):
    preds = probs.argmax(1)
    rec = [(preds[labels == c] == c).mean() for c in range(num_classes) if (labels == c).any()]
    per = {}
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        fn = ((preds != c) & (labels == c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": float(pr), "recall": float(rc),
                  "f1": float(2 * pr * rc / (pr + rc)) if pr + rc else 0.0,
                  "support": int((labels == c).sum())}
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for p_, l_ in zip(preds, labels):
        cm[l_][p_] += 1
    return {"n": int(len(labels)), "accuracy": float((preds == labels).mean()),
            "balanced_accuracy": float(np.mean(rec)),
            "macro_f1": float(np.mean([v["f1"] for v in per.values()])),
            "per_class": per, "confusion_matrix": cm.tolist(),
            "ece": expected_calibration_error(probs, labels)}


def plot_reliability(probs_before, probs_after, labels, out_path, n_bins=10):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, pr, ttl in ((ax[0], probs_before, "Before temperature scaling"),
                       (ax[1], probs_after, "After temperature scaling")):
        conf, pred = pr.max(1), pr.argmax(1)
        edges = np.linspace(0, 1, n_bins + 1)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mk = (conf > lo) & (conf <= hi)
            if mk.sum():
                xs.append(conf[mk].mean())
                ys.append((pred[mk] == labels[mk]).mean())
        a.plot([0, 1], [0, 1], "k--", label="perfect")
        a.plot(xs, ys, "o-", label="model")
        a.set_title(f"{ttl}\nECE={expected_calibration_error(pr, labels):.3f}")
        a.set_xlabel("confidence")
        a.set_ylabel("accuracy")
        a.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def gradcam_review(model, cfg, device, test_root, class_to_idx, out_dir, per_class=12):
    """Grad-CAM overlays + two quantitative proxies for background reliance.
    border_ratio  : share of heat in the outer 15% frame band / its area share (>1 = edge-heavy)
    nongreen_heat : share of the top-20% heat pixels that are NOT vegetation-coloured
                    (flowers / water also score here, so it is only a screening proxy)
    Final judgement still needs a visual look at gradcam_montage_*.jpg."""
    from train_mobilenetv2 import get_transforms
    tf = get_transforms(cfg, "test")
    cam = GradCAM(model, "backbone.features.18")
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    rng = np.random.RandomState(0)
    stats = {"border_ratio": [], "nongreen_heat": []}
    for cls in class_to_idx:
        files = sorted((Path(test_root) / cls).glob("*.jpg"))
        if not files:
            continue
        pick = [files[i] for i in rng.choice(len(files), min(per_class, len(files)), replace=False)]
        tiles = []
        for f in pick:
            img = Image.open(f).convert("RGB")
            x = tf(img).unsqueeze(0).to(device)
            with torch.enable_grad():
                hm = cam.generate(x)
            with torch.no_grad():
                pred = idx_to_class[int(model(x).argmax())]
            base = np.array(img.resize((256, 256)).crop((16, 16, 240, 240)))   # same crop the model sees
            hm224 = cv2.resize(hm, (224, 224))
            band = np.zeros((224, 224), bool)
            b = int(224 * 0.15)
            band[:b] = band[-b:] = True
            band[:, :b] = band[:, -b:] = True
            tot = hm224.sum() + 1e-9
            stats["border_ratio"].append(float(hm224[band].sum() / tot / band.mean()))
            hsv = cv2.cvtColor(base, cv2.COLOR_RGB2HSV)
            green = (hsv[..., 0] > 25) & (hsv[..., 0] < 95) & (hsv[..., 1] > 40)
            top = hm224 >= np.quantile(hm224, 0.8)
            stats["nongreen_heat"].append(float((~green[top]).mean()))
            heat = cv2.applyColorMap(np.uint8(255 * hm224), cv2.COLORMAP_JET)[..., ::-1]
            ov = cv2.addWeighted(base, 0.55, heat, 0.45, 0)
            cv2.putText(ov, f"pred {pred}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(np.concatenate([base, ov], 0))
        cols = 6
        pad = np.zeros_like(tiles[0])
        rows_img = [np.concatenate(tiles[i:i + cols] + [pad] * (cols - len(tiles[i:i + cols])), 1)
                    for i in range(0, len(tiles), cols)]
        Image.fromarray(np.concatenate(rows_img, 0)).save(Path(out_dir) / f"gradcam_montage_{cls}.jpg", quality=88)
    return {k: {"mean": float(np.mean(v)), "p90": float(np.percentile(v, 90)),
                "share_flagged": float(np.mean(np.array(v) > (1.25 if k == "border_ratio" else 0.6)))}
            for k, v in stats.items()}


# ─────────────────────────────────────────────────────────────
# MAIN EVALUATION ENTRY POINT
# ─────────────────────────────────────────────────────────────

def main(config_path: str = "config.yaml", checkpoint_path: str = None) -> None:
    import pandas as pd
    from train_mobilenetv2 import SWaMSMobileNetV2, get_transforms
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_root = Path(cfg["dataset"]["root"])
    nc = cfg["model"]["num_classes"]

    model = SWaMSMobileNetV2(num_classes=nc, pretrained=False,
                             dropout_rate=cfg["model"]["dropout_rate"]).to(device)
    if checkpoint_path is None:
        cks = sorted(Path(cfg["checkpointing"]["save_dir"]).glob("mobilenetv2_swams_stage2_*.pth"),
                     key=lambda q: float(q.stem.split("balacc")[1]))
        checkpoint_path = str(cks[-1])
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")

    train_ds = datasets.ImageFolder(root=cfg["dataset"]["train_dir"])
    class_to_idx = train_ds.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(nc)]
    tf = get_transforms(cfg, "test")
    nw = cfg["training"]["num_workers"]

    def mk(split):
        return DataLoader(FolderSet(ds_root / split, class_to_idx, tf), batch_size=32,
                          shuffle=False, num_workers=nw)

    out_dir = Path("./training/evaluation") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    pools = {}
    for name in ("val", "test", "unseen_species", "source_heldout"):
        if (ds_root / name).exists():
            pools[name] = collect_logits(model, mk(name), device)
            print(f"  {name}: {len(pools[name][1])} images")

    # temperature scaling, fitted on VAL only
    vl, vy = pools["val"]
    T = nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.05, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(vl / T, vy)
        loss.backward()
        return loss

    opt.step(closure)
    temp = float(T.item())
    print(f"\nOptimal temperature (fit on val): {temp:.4f}")

    results = {"checkpoint": checkpoint_path, "temperature": temp, "class_mapping": idx_to_class}

    def soft(lg, t=1.0):
        return torch.softmax(lg / t, 1).numpy()

    for name, (lg, y) in pools.items():
        r_raw = metrics_from_probs(soft(lg), y.numpy(), nc)
        r_cal = metrics_from_probs(soft(lg, temp), y.numpy(), nc)
        r_raw["ece_after_temperature_scaling"] = r_cal["ece"]
        results[name] = r_raw
        print(f"\n[{name}] n={r_raw['n']}  acc={r_raw['accuracy']:.3f}  bal_acc={r_raw['balanced_accuracy']:.3f}  "
              f"macroF1={r_raw['macro_f1']:.3f}  ECE {r_raw['ece']:.3f} -> {r_cal['ece']:.3f} (after T-scaling)")
        print("   per-class F1:", {idx_to_class[c]: round(v["f1"], 3) for c, v in r_raw["per_class"].items()})
        plot_confusion_matrix(r_raw["confusion_matrix"], class_names,
                              str(out_dir / f"confusion_matrix_{name}.png"), f"Confusion matrix - {name}")
    tl, ty = pools["test"]
    plot_reliability(soft(tl), soft(tl, temp), ty.numpy(), str(out_dir / "reliability_test.png"))
    plot_confidence_distribution(soft(tl), ty.numpy(), idx_to_class, str(out_dir / "confidence_distribution.png"))

    thr = cfg["evaluation"]["confidence_threshold"]
    pc = soft(tl, temp)
    keep = pc.max(1) >= thr
    results["test_with_uncertain_threshold"] = {
        "threshold": thr, "coverage": float(keep.mean()),
        "accuracy_on_confident": float((pc.argmax(1)[keep] == ty.numpy()[keep]).mean()) if keep.any() else None}

    # per-taxon accuracy (memorisation / weak-taxa check)
    taxa = pd.read_csv(ds_root.parent / "metadata" / "image_manifest.csv", dtype=str).set_index("image_id")["taxon_id"]
    for name in ("test", "unseen_species", "source_heldout"):
        if name not in pools:
            continue
        items = FolderSet(ds_root / name, class_to_idx, tf).items
        pred = pools[name][0].argmax(1).numpy()
        yy = pools[name][1].numpy()
        dfp = pd.DataFrame({"taxon": [taxa.get(f.stem, "?") for f, _ in items], "ok": pred == yy,
                            "true": [idx_to_class[v] for v in yy]})
        pt = dfp.groupby(["true", "taxon"]).ok.agg(["mean", "count"]).round(3)
        results[f"per_taxon_{name}"] = {f"{a}|{b}": {"acc": float(r["mean"]), "n": int(r["count"])}
                                         for (a, b), r in pt.iterrows()}
        print(f"\nPer-taxon accuracy [{name}] (worst 8):")
        print(pt.sort_values("mean").head(8).to_string())

    print("\n-- Grad-CAM review --")
    results["gradcam"] = gradcam_review(model, cfg, device, ds_root / "test", class_to_idx, out_dir)
    print("  ", results["gradcam"])

    t = results["test"]
    f1s = [v["f1"] for v in t["per_class"].values()]
    acc = {
        "balanced_accuracy>=0.75": t["balanced_accuracy"] >= 0.75,
        "all_class_f1>=0.65": min(f1s) >= 0.65,
        "ece_after_T<=0.10": t["ece_after_temperature_scaling"] <= 0.10,
    }
    if "unseen_species" in results:
        acc["unseen_species_gap<20pp"] = (t["balanced_accuracy"] - results["unseen_species"]["balanced_accuracy"]) < 0.20
    if "source_heldout" in results:
        acc["source_heldout_gap<10pp"] = (t["balanced_accuracy"] - results["source_heldout"]["balanced_accuracy"]) < 0.10
    results["acceptance"] = acc
    print("\nAcceptance gates:", json.dumps(acc, indent=2))
    json.dump(results, open(out_dir / "evaluation_report.json", "w"), indent=2)
    json.dump({"temperature": temp, "confidence_threshold": thr, "class_to_idx": class_to_idx},
              open(Path(cfg["output"]["onnx_path"]).parent / "calibration.json", "w"), indent=2)
    print(f"\nAll outputs in {out_dir}")
    print("REMINDER: output is a qualitative VL/L/M/H prior - NOT litres/day, NOT ETo.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SWaMS India MobileNetV2 Evaluator")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pth checkpoint (default: best stage-2)")
    args = parser.parse_args()
    main(args.config, args.checkpoint)
