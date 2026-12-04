"""
SWaMS India — MobileNetV2 Plant Water-Need Classifier
=====================================================
Training pipeline for qualitative plant water-need classification.

Classes:
    VL = Very Low water need
    L  = Low water need
    M  = Moderate water need
    H  = High water need

Architecture:
    MobileNetV2 (ImageNet pretrained)
    → GlobalAveragePooling2D
    → Dropout
    → Dense(4, softmax)

Training strategy:
    Stage 1: Freeze backbone, train classification head
    Stage 2: Unfreeze upper layers, fine-tune with smaller LR

IMPORTANT:
    This model predicts VL/L/M/H + confidence only.
    It does NOT calculate ETo, ETc, or irrigation volumes.
    Its output is a qualitative plant water-need prior for the
    downstream SWaMS irrigation decision system.

References:
    - Sandler et al. (2018) — MobileNetV2
    - FAO-56 (Allen et al., 1998) — for downstream irrigation layer
    - SWaMS India Dataset Card — dataset/reports/dataset_card.md
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import random
import numpy as np
import json
import yaml
import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from torchvision.models import MobileNetV2, MobileNet_V2_Weights

# ─────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────────────────────
# CONFIG LOADER
# ─────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────────────────────

def get_transforms(cfg: dict, split: str = "train") -> transforms.Compose:
    """
    Build transforms for train/val/test splits.
    
    Augmentation rules:
    - Only applied to TRAINING data
    - After split (never before)
    - No augmentations that distort plant morphology severely
    - No synthetic plant generation
    """
    aug = cfg["augmentation"]
    mean = cfg["model"]["normalize_mean"]
    std = cfg["model"]["normalize_std"]
    input_size = cfg["model"]["input_size"][0]

    if split == "train":
        transform_list = [
            transforms.Resize((input_size + 32, input_size + 32)),
        ]
        if aug["train"]["random_horizontal_flip"]:
            transform_list.append(transforms.RandomHorizontalFlip())
        if aug["train"]["random_rotation_degrees"] > 0:
            transform_list.append(
                transforms.RandomRotation(aug["train"]["random_rotation_degrees"])
            )
        transform_list.append(
            transforms.RandomCrop(
                input_size,
                padding=aug["train"]["random_crop"]["padding"]
            )
        )
        zoom = aug["train"]["random_zoom"]
        transform_list.append(
            transforms.RandomResizedCrop(
                input_size,
                scale=(zoom["min_scale"], zoom["max_scale"]),
                ratio=(0.8, 1.25),
            )
        )
        cj = aug["train"]["color_jitter"]
        transform_list.append(
            transforms.ColorJitter(
                brightness=cj["brightness"],
                contrast=cj["contrast"],
                saturation=cj["saturation"],
                hue=cj["hue"],
            )
        )
        if aug["train"].get("random_grayscale_prob", 0) > 0:
            transform_list.append(
                transforms.RandomGrayscale(p=aug["train"]["random_grayscale_prob"])
            )
    else:
        # Validation and test: deterministic, no augmentation
        transform_list = [
            transforms.Resize((input_size + 32, input_size + 32)),
            transforms.CenterCrop(input_size),
        ]

    transform_list += [
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    return transforms.Compose(transform_list)


# ─────────────────────────────────────────────────────────────
# DATASETS AND DATALOADERS
# ─────────────────────────────────────────────────────────────

def get_dataloaders(cfg: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders."""
    train_transform = get_transforms(cfg, "train")
    val_transform = get_transforms(cfg, "val")
    test_transform = get_transforms(cfg, "test")

    train_dataset = datasets.ImageFolder(
        root=cfg["dataset"]["train_dir"],
        transform=train_transform
    )
    val_dataset = datasets.ImageFolder(
        root=cfg["dataset"]["val_dir"],
        transform=val_transform
    )
    test_dataset = datasets.ImageFolder(
        root=cfg["dataset"]["test_dir"],
        transform=test_transform
    )

    # Log class mapping
    print(f"Class to index mapping: {train_dataset.class_to_idx}")
    print(f"Train size: {len(train_dataset)}")
    print(f"Val size:   {len(val_dataset)}")
    print(f"Test size:  {len(test_dataset)}")

    # Optional: Weighted sampler for class imbalance
    # (Only activate if data collection fails to balance classes)
    if cfg["class_imbalance"]["weighted_sampler"]:
        targets = [sample[1] for sample in train_dataset.samples]
        class_counts = np.bincount(targets)
        class_weights = 1.0 / class_counts
        sample_weights = [class_weights[t] for t in targets]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle = False
    else:
        sampler = None
        shuffle = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["training"]["stage1"]["batch_size"],
        shuffle=shuffle,
        sampler=sampler,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=cfg["training"]["pin_memory"],
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["training"]["stage1"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=cfg["training"]["pin_memory"],
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg["training"]["stage1"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=cfg["training"]["pin_memory"],
    )
    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────────────────────
# MODEL DEFINITION
# ─────────────────────────────────────────────────────────────

class SWaMSMobileNetV2(nn.Module):
    """
    MobileNetV2-based plant water-need classifier for SWaMS India.
    
    Architecture:
        Input: 224 × 224 × 3
               ↓
        MobileNetV2 backbone (ImageNet pretrained)
               ↓
        GlobalAveragePooling2D (via AdaptiveAvgPool2d)
               ↓
        Dropout
               ↓
        Dense(4, softmax via CrossEntropyLoss)
    
    Output:
        Probabilities for [H, L, M, VL] (alphabetical, as ImageFolder creates)
        → Mapped to semantic classes via class_to_idx
    
    IMPORTANT:
        Output is VL/L/M/H + confidence.
        NOT litres/day. NOT ETo. NOT ETc.
        Used as qualitative prior in SWaMS irrigation system.
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
    ) -> None:
        super(SWaMSMobileNetV2, self).__init__()

        if pretrained:
            weights = MobileNet_V2_Weights.IMAGENET1K_V1
            self.backbone = models.mobilenet_v2(weights=weights)
        else:
            self.backbone = models.mobilenet_v2(weights=None)

        # Replace classifier head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def train(self, mode: bool = True):
        """Keep BatchNorm layers whose weights are frozen in eval mode, so Stage 1
        does not silently overwrite the pretrained ImageNet BN running statistics."""
        super().train(mode)
        if mode:
            for m in self.backbone.features.modules():
                if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad:
                    m.eval()
        return self

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters for Stage 1 training."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        print("Backbone frozen. Only classifier head will be trained.")

    def unfreeze_top_layers(self, from_layer: str = "features.14") -> None:
        """
        Unfreeze top layers of MobileNetV2 for Stage 2 fine-tuning.
        Unfreeze from 'from_layer' onwards.
        """
        unfreeze = False
        for name, param in self.backbone.named_parameters():
            if from_layer in name:
                unfreeze = True
            if unfreeze:
                param.requires_grad = True
        
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"Stage 2: {trainable:,}/{total:,} parameters trainable "
              f"({100*trainable/total:.1f}%)")


# ─────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> Tuple[float, float]:
    """Run one training epoch. Returns (loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int = 4,
) -> Dict:
    """
    Evaluate model on a given DataLoader.
    
    Returns dict with loss, accuracy, per-class metrics.
    """
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * inputs.size(0)

        probs = torch.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Accuracy
    accuracy = (all_preds == all_labels).mean()

    # Balanced accuracy
    per_class_recall = []
    for c in range(num_classes):
        mask = all_labels == c
        if mask.sum() > 0:
            per_class_recall.append((all_preds[mask] == c).mean())
    balanced_accuracy = np.mean(per_class_recall)

    # Per-class precision, recall, f1
    per_class_metrics = {}
    for c in range(num_classes):
        tp = ((all_preds == c) & (all_labels == c)).sum()
        fp = ((all_preds == c) & (all_labels != c)).sum()
        fn = ((all_preds != c) & (all_labels == c)).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
               if (precision + recall) > 0 else 0.0)
        per_class_metrics[c] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

    # Macro averages
    macro_precision = np.mean([m["precision"] for m in per_class_metrics.values()])
    macro_recall = np.mean([m["recall"] for m in per_class_metrics.values()])
    macro_f1 = np.mean([m["f1"] for m in per_class_metrics.values()])

    # Confusion matrix
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for p, l in zip(all_preds, all_labels):
        cm[l][p] += 1

    return {
        "loss": running_loss / len(all_labels),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "all_probs": all_probs,
        "all_preds": all_preds,
        "all_labels": all_labels,
    }


# ─────────────────────────────────────────────────────────────
# TRAINING STAGE
# ─────────────────────────────────────────────────────────────

def train_stage(
    stage: int,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: dict,
    device: torch.device,
    checkpoint_dir: Path,
) -> nn.Module:
    """Run one training stage with early stopping and checkpointing."""
    stage_key = f"stage{stage}"
    stage_cfg = cfg["training"][stage_key]

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=stage_cfg["learning_rate"],
        weight_decay=stage_cfg["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=stage_cfg["epochs"]
    )
    criterion = nn.CrossEntropyLoss()

    use_amp = torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    best_metric = -1.0
    best_state = None
    patience_counter = 0
    history = []

    for epoch in range(1, stage_cfg["epochs"] + 1):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        m_key = stage_cfg["early_stopping_metric"].replace("val_", "")
        monitor = val_metrics.get(m_key, val_metrics.get(stage_cfg["early_stopping_metric"], val_metrics.get("balanced_accuracy", 0.0)))
        print(
            f"Stage {stage} | Epoch {epoch:03d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Balanced Acc: {val_metrics['balanced_accuracy']:.4f} | "
            f"Val Macro F1: {val_metrics['macro_f1']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        })

        if monitor > best_metric:
            best_metric = monitor
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            ckpt_path = checkpoint_dir / (
                f"mobilenetv2_swams_stage{stage}_"
                f"ep{epoch:02d}_"
                f"balacc{monitor:.4f}.pth"
            )
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_metric": best_metric,
                "config": cfg,
            }, ckpt_path)
            print(f"  → Checkpoint saved: {ckpt_path.name}")
        else:
            patience_counter += 1
            if patience_counter >= stage_cfg["early_stopping_patience"]:
                print(f"Early stopping at epoch {epoch}.")
                break

    # Restore the best-validation weights (otherwise the LAST epoch would be used
    # for the next stage / final test, which is not what the checkpoint name says)
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Stage {stage}: restored best weights (val {stage_cfg['early_stopping_metric']}={best_metric:.4f})")

    # Save training history
    history_path = checkpoint_dir / f"stage{stage}_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    return model


# ─────────────────────────────────────────────────────────────
# INFERENCE WITH CONFIDENCE
# ─────────────────────────────────────────────────────────────

def predict_single_image(
    model: nn.Module,
    image_path: str,
    cfg: dict,
    device: torch.device,
    idx_to_class: Dict[int, str],
    confidence_threshold: float = 0.60,
) -> Dict:
    """
    Predict water-need class for a single image.
    
    Returns structured prediction with class, confidence, and all probabilities.
    
    IMPORTANT:
        predicted_class is VL/L/M/H — a qualitative prior only.
        It is NOT irrigation volume, NOT ETo, NOT litres/day.
    
    The downstream SWaMS system combines this with IoT sensor data
    and FAO-56 based ET calculations to determine irrigation amounts.
    """
    from PIL import Image

    transform = get_transforms(cfg, "test")
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1).squeeze().cpu().numpy()

    predicted_idx = int(np.argmax(probs))
    predicted_class = idx_to_class[predicted_idx]
    confidence = float(probs[predicted_idx])

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "prediction_status": "OK" if confidence >= confidence_threshold else "UNCERTAIN",
        "confidence_threshold": confidence_threshold,
        "probabilities": {
            idx_to_class[i]: round(float(p), 4)
            for i, p in enumerate(probs)
        },
        "note": (
            "This is a qualitative water-need prior (VL/L/M/H). "
            "It is NOT irrigation volume or litres/day. "
            "Combine with IoT sensor data and FAO-56 ET calculations "
            "in the SWaMS irrigation decision layer."
        ),
    }


# ─────────────────────────────────────────────────────────────
# MAIN TRAINING ENTRY POINT
# ─────────────────────────────────────────────────────────────

def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    set_seed(cfg["training"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Prepare directories
    checkpoint_dir = Path(cfg["checkpointing"]["save_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg["logging"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\n── Loading datasets ──")
    train_loader, val_loader, test_loader = get_dataloaders(cfg)

    # Build model
    print("\n── Building SWaMS MobileNetV2 model ──")
    model = SWaMSMobileNetV2(
        num_classes=cfg["model"]["num_classes"],
        pretrained=cfg["model"]["pretrained"],
        dropout_rate=cfg["model"]["dropout_rate"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # ──────────────────────────────────────────────────────────
    # STAGE 1: Train classification head only (backbone frozen)
    # ──────────────────────────────────────────────────────────
    print("\n═══ STAGE 1: Training classification head (backbone frozen) ═══")
    model.freeze_backbone()
    trainable_s1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters (Stage 1): {trainable_s1:,}")
    model = train_stage(1, model, train_loader, val_loader, cfg, device, checkpoint_dir)

    # ──────────────────────────────────────────────────────────
    # STAGE 2: Fine-tune upper backbone layers
    # ──────────────────────────────────────────────────────────
    print("\n═══ STAGE 2: Fine-tuning upper MobileNetV2 layers ═══")
    unfreeze_layer = cfg["training"]["stage2"]["unfreeze_from_layer"]
    model.unfreeze_top_layers(from_layer=unfreeze_layer)
    model = train_stage(2, model, train_loader, val_loader, cfg, device, checkpoint_dir)

    # ──────────────────────────────────────────────────────────
    # FINAL EVALUATION ON TEST SET
    # ──────────────────────────────────────────────────────────
    print("\n═══ FINAL TEST SET EVALUATION ═══")
    criterion = nn.CrossEntropyLoss()
    test_metrics = evaluate(model, test_loader, criterion, device, cfg["model"]["num_classes"])

    # Reconstruct idx_to_class from ImageFolder ordering
    temp_ds = datasets.ImageFolder(root=cfg["dataset"]["train_dir"])
    idx_to_class = {v: k for k, v in temp_ds.class_to_idx.items()}

    print(f"\n{'='*60}")
    print(f"SWaMS India MobileNetV2 — Final Test Results")
    print(f"{'='*60}")
    print(f"Accuracy:          {test_metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print(f"Macro Precision:   {test_metrics['macro_precision']:.4f}")
    print(f"Macro Recall:      {test_metrics['macro_recall']:.4f}")
    print(f"Macro F1:          {test_metrics['macro_f1']:.4f}")
    print(f"\nPer-Class Results:")
    print(f"{'Class':<8} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print(f"{'─'*42}")
    for idx, class_name in idx_to_class.items():
        m = test_metrics["per_class"][idx]
        print(f"{class_name:<8} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f}")

    print(f"\nConfusion Matrix (rows=actual, cols=predicted):")
    class_order = [idx_to_class[i] for i in range(cfg["model"]["num_classes"])]
    print(f"{'':>4}  " + "  ".join(f"{c:>6}" for c in class_order))
    for i, row in enumerate(test_metrics["confusion_matrix"]):
        print(f"{class_order[i]:>4}  " + "  ".join(f"{v:>6}" for v in row))

    # Save test results
    results_path = log_dir / f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    save_results = {
        k: v for k, v in test_metrics.items()
        if k not in ["all_probs", "all_preds", "all_labels"]
    }
    save_results["class_mapping"] = idx_to_class
    with open(results_path, "w") as f:
        json.dump(save_results, f, indent=2)
    print(f"\nTest results saved: {results_path}")

    # ──────────────────────────────────────────────────────────
    # EXPORT
    # ──────────────────────────────────────────────────────────
    if cfg["output"]["export_torchscript"]:
        model.eval()
        example = torch.randn(1, 3, 224, 224).to(device)
        traced = torch.jit.trace(model, example)
        ts_path = cfg["output"]["torchscript_path"]
        Path(ts_path).parent.mkdir(parents=True, exist_ok=True)
        traced.save(ts_path)
        print(f"TorchScript saved: {ts_path}")

    if cfg["output"]["export_onnx"]:
        model.eval()
        dummy = torch.randn(1, 3, 224, 224).to(device)
        onnx_path = cfg["output"]["onnx_path"]
        torch.onnx.export(
            model,
            dummy,
            onnx_path,
            export_params=True,
            opset_version=13,
            input_names=["plant_image"],
            output_names=["water_need_logits"],
            dynamic_axes={
                "plant_image": {0: "batch_size"},
                "water_need_logits": {0: "batch_size"},
            },
        )
        print(f"ONNX model saved: {onnx_path}")

    print("\n── Training complete ──")
    print("IMPORTANT: Model output = VL/L/M/H qualitative water-need class.")
    print("This is NOT irrigation volume. NOT ETo. NOT ETc.")
    print("Combine with sensor data and FAO-56 ET in SWaMS irrigation controller.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SWaMS India MobileNetV2 Trainer")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration YAML file",
    )
    args = parser.parse_args()
    main(args.config)
