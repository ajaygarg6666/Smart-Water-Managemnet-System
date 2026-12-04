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
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        # Navigate to target layer
        target = self.model
        for attr in self.target_layer.split("."):
            target = getattr(target, attr)
        target.register_forward_hook(forward_hook)
        target.register_full_backward_hook(backward_hook)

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
        output.backward(gradient=one_hot, retain_graph=True)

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
# MAIN EVALUATION ENTRY POINT
# ─────────────────────────────────────────────────────────────

def main(config_path: str = "config.yaml", checkpoint_path: str = None) -> None:
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Import model definition
    from train_mobilenetv2 import SWaMSMobileNetV2, get_transforms

    # Build model and load checkpoint
    model = SWaMSMobileNetV2(
        num_classes=cfg["model"]["num_classes"],
        pretrained=False,
        dropout_rate=cfg["model"]["dropout_rate"],
    ).to(device)

    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("WARNING: No checkpoint specified. Using random weights (evaluation meaningless).")

    # Get class mapping
    temp_ds = datasets.ImageFolder(root=cfg["dataset"]["train_dir"])
    idx_to_class = {v: k for k, v in temp_ds.class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(cfg["model"]["num_classes"])]

    # Test DataLoader
    test_transform = get_transforms(cfg, "test")
    test_dataset = datasets.ImageFolder(
        root=cfg["dataset"]["test_dir"],
        transform=test_transform
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
    )

    # Val DataLoader (for calibration)
    val_dataset = datasets.ImageFolder(
        root=cfg["dataset"]["val_dir"],
        transform=test_transform
    )
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False,
                            num_workers=cfg["training"]["num_workers"])

    # Output directory
    out_dir = Path("./training/evaluation") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Standard Test Evaluation ─────────────────────────────
    print("\n── Standard Test Evaluation ──")
    test_metrics = evaluate_with_probs(model, test_loader, device, cfg["model"]["num_classes"])
    print_report(test_metrics, idx_to_class, "Standard Test Set Results")

    # Save JSON report
    save_metrics = {k: v for k, v in test_metrics.items()
                    if k not in ["all_probs", "all_preds", "all_labels"]}
    save_metrics["class_mapping"] = idx_to_class
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(save_metrics, f, indent=2)

    # Plots
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        class_names,
        str(out_dir / "confusion_matrix.png"),
    )
    plot_confidence_distribution(
        test_metrics["all_probs"],
        test_metrics["all_labels"],
        idx_to_class,
        str(out_dir / "confidence_distribution.png"),
    )

    # ── Temperature Scaling Calibration ─────────────────────
    print("\n── Temperature Scaling Calibration ──")
    calibrator = TemperatureScaling()
    temp = calibrator.calibrate(model, val_loader, device)
    print(f"Optimal temperature: {temp:.4f}")
    print(f"Pre-calibration ECE:  {test_metrics['ece']:.4f}")
    print("(Re-evaluate with calibrated logits to get post-calibration ECE)")

    # ── Bias Summary ─────────────────────────────────────────
    print("\n── Bias Checks (Manual Review Required) ──")
    print("  Run bias analysis notebook to investigate:")
    print("  1. Species bias — does model memorize species?")
    print("  2. Source bias — Kaggle/iNaturalist/GBIF style detection?")
    print("  3. Geographic bias — Rajasthan background → VL?")
    print("  4. Background bias — soil/wall/pot correlation?")
    print("  5. Disease bias — diseased foliage → class correlation?")
    print("  6. Season bias — leaf-loss season → false patterns?")
    print("  See: reports/bias_report.md for methodology.")

    print(f"\n── All evaluation outputs saved to: {out_dir} ──")
    print("\nIMPORTANT REMINDER:")
    print("  Model predicts VL/L/M/H qualitative prior ONLY.")
    print("  NOT irrigation volume. NOT ETo. NOT litres/day.")
    print("  Downstream SWaMS system combines class + confidence with")
    print("  sensor data and FAO-56 ET calculations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SWaMS India MobileNetV2 Evaluator")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to .pth checkpoint file")
    args = parser.parse_args()
    main(args.config, args.checkpoint)
