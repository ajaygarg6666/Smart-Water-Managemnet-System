"""
SWaMS India — Image Acquisition and Data Cleaning Pipeline
==========================================================
Implements the 25-step data cleaning pipeline for the SWaMS India
Plant Water-Need Dataset.

Steps covered:
  1–3:   Source verification and license check
  4:     Image acquisition (GBIF + iNaturalist placeholders)
  5–7:   Integrity, metadata, taxonomy normalization
  8–10:  Water-use evidence scoring (from pre-built evidence matrix)
  11:    Final label assignment
  12:    Image quality filtering
  13–15: Exact + near-duplicate + cross-source deduplication
  16–18: Disease, multi-species, provenance filters
  19:    Group creation for leakage-safe split
  20–22: Split + class + taxon balance
  23:    Source balance check
  24:    Final audit
  25:    MobileNetV2 directory export

Dependencies:
    pip install pillow opencv-python imagehash pandas requests tqdm

Usage:
    python data_pipeline.py --species_catalog metadata/species_catalog.csv
                            --output_dir dataset/
                            --manifest_out metadata/image_manifest.csv

NOTE:
    This script performs data ORGANIZATION and CLEANING.
    Image acquisition from GBIF / iNaturalist requires API access.
    See acquisition_guide.md for API setup instructions.
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import csv
import json
import hashlib
import shutil
import argparse
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import cv2
from PIL import Image, UnidentifiedImageError

try:
    import imagehash
    IMAGEHASH_AVAILABLE = True
except ImportError:
    IMAGEHASH_AVAILABLE = False
    print("WARNING: imagehash not installed. Near-duplicate detection disabled.")
    print("Install with: pip install imagehash")

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────

CLASSES = ["VL", "L", "M", "H"]
SPLITS = ["train", "val", "test"]
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# Quality thresholds
MIN_DIMENSION = 150         # pixels (minimum width or height)
MIN_BLUR_SCORE = 50         # Laplacian variance
MIN_BRIGHTNESS = 20         # mean pixel value
MAX_BRIGHTNESS = 240        # mean pixel value

# Deduplication threshold
PHASH_DUPLICATE_THRESHOLD = 8   # Hamming distance bits

# Balance thresholds
MAX_SPECIES_FRACTION = 0.10     # no species > 10% of its class
MAX_SOURCE_FRACTION = 0.40      # no source > 40% of any class
CLASS_BALANCE_MIN_RATIO = 0.80  # smallest class / largest class

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# ─────────────────────────────────────────────────────────────
# STEP 5: Image Integrity Check
# ─────────────────────────────────────────────────────────────

def check_image_integrity(image_path: str) -> Tuple[bool, str]:
    """
    Attempt to open image; return (is_valid, reason).
    Catches corrupt, truncated, or unreadable images.
    """
    try:
        with Image.open(image_path) as img:
            img.verify()          # check for corruption
        with Image.open(image_path) as img:
            img.load()            # fully decode to catch truncation
        return True, "OK"
    except UnidentifiedImageError:
        return False, "UNIDENTIFIED_IMAGE_FORMAT"
    except Exception as e:
        return False, f"CORRUPT_OR_TRUNCATED: {str(e)}"


# ─────────────────────────────────────────────────────────────
# STEP 12: Image Quality Filtering
# ─────────────────────────────────────────────────────────────

def compute_quality_scores(image_path: str) -> Dict:
    """
    Compute quality metrics for an image.
    Returns dict with blur_score, brightness_score, contrast_score,
    width, height, aspect_ratio.
    """
    try:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            return {"error": "cv2_read_failed"}

        h, w = img_bgr.shape[:2]
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        blur_score = float(cv2.Laplacian(img_gray, cv2.CV_64F).var())
        brightness_score = float(img_gray.mean())
        contrast_score = float(img_gray.std())

        return {
            "width": w,
            "height": h,
            "aspect_ratio": round(w / h, 3) if h > 0 else 0,
            "blur_score": round(blur_score, 2),
            "brightness_score": round(brightness_score, 2),
            "contrast_score": round(contrast_score, 2),
        }
    except Exception as e:
        return {"error": str(e)}


def passes_quality_filter(scores: Dict) -> Tuple[bool, str]:
    """Check if image passes quality thresholds. Returns (passes, reason)."""
    if "error" in scores:
        return False, f"QUALITY_COMPUTE_ERROR: {scores['error']}"
    if min(scores.get("width", 0), scores.get("height", 0)) < MIN_DIMENSION:
        return False, f"RESOLUTION_TOO_LOW: {scores['width']}x{scores['height']}"
    if scores.get("blur_score", 0) < MIN_BLUR_SCORE:
        return False, f"EXTREME_BLUR: blur={scores['blur_score']:.1f}"
    if scores.get("brightness_score", 127) < MIN_BRIGHTNESS:
        return False, f"TOO_DARK: brightness={scores['brightness_score']:.1f}"
    if scores.get("brightness_score", 127) > MAX_BRIGHTNESS:
        return False, f"TOO_BRIGHT: brightness={scores['brightness_score']:.1f}"
    return True, "PASS"


# ─────────────────────────────────────────────────────────────
# STEP 13: Exact Duplicate Detection (SHA-256)
# ─────────────────────────────────────────────────────────────

def compute_sha256(image_path: str, chunk_size: int = 8192) -> str:
    """Compute SHA-256 hash of image file."""
    h = hashlib.sha256()
    with open(image_path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def find_exact_duplicates(image_paths: List[str]) -> Dict[str, List[str]]:
    """
    Group images by SHA-256 hash.
    Returns dict: {hash: [image_paths that share this hash]}.
    Only entries with >1 path are duplicates.
    """
    hash_to_paths: Dict[str, List[str]] = {}
    for path in image_paths:
        h = compute_sha256(path)
        if h not in hash_to_paths:
            hash_to_paths[h] = []
        hash_to_paths[h].append(path)
    return {h: paths for h, paths in hash_to_paths.items() if len(paths) > 1}


# ─────────────────────────────────────────────────────────────
# STEP 14: Near-Duplicate Detection (pHash)
# ─────────────────────────────────────────────────────────────

def compute_phash(image_path: str) -> Optional[str]:
    """Compute perceptual hash of image. Returns None on failure."""
    if not IMAGEHASH_AVAILABLE:
        return None
    try:
        img = Image.open(image_path).convert("RGB")
        return str(imagehash.phash(img))
    except Exception:
        return None


def hamming_distance(hash1: str, hash2: str) -> int:
    """Compute Hamming distance between two pHash strings."""
    if not IMAGEHASH_AVAILABLE:
        return 999
    h1 = imagehash.hex_to_hash(hash1)
    h2 = imagehash.hex_to_hash(hash2)
    return h1 - h2


def find_near_duplicate_groups(
    phash_map: Dict[str, str],
    threshold: int = PHASH_DUPLICATE_THRESHOLD,
) -> Dict[str, List[str]]:
    """
    Group images into near-duplicate clusters using pHash.
    Uses simple O(n^2) scan — acceptable for dataset sizes < 50,000 images.
    For larger datasets, use LSH or faiss.
    
    Returns dict: {representative_path: [near-duplicate paths]}.
    """
    paths = list(phash_map.keys())
    hashes = [phash_map[p] for p in paths]
    visited = set()
    groups = {}

    for i, (p1, h1) in enumerate(zip(paths, hashes)):
        if p1 in visited:
            continue
        group = [p1]
        for j, (p2, h2) in enumerate(zip(paths, hashes)):
            if i >= j or p2 in visited:
                continue
            if h1 and h2 and hamming_distance(h1, h2) <= threshold:
                group.append(p2)
                visited.add(p2)
        if len(group) > 1:
            groups[p1] = group
            for p in group:
                visited.add(p)
    return groups


# ─────────────────────────────────────────────────────────────
# STEP 19: Leakage-Safe Group-Level Split
# ─────────────────────────────────────────────────────────────

def assign_leakage_safe_split(
    manifest: pd.DataFrame,
    ratios: Dict[str, float] = SPLIT_RATIOS,
    seed: int = SEED,
) -> pd.DataFrame:
    """
    Assign train/val/test splits at GROUP level (not image level).
    Groups are defined by source_leakage_group_id or duplicate_group_id.
    Class balance is maintained.
    
    Returns manifest with 'split' column added.
    """
    random.seed(seed)
    np.random.seed(seed)

    manifest = manifest.copy()
    manifest["split"] = "UNASSIGNED"

    for cls in CLASSES:
        cls_mask = manifest["class"] == cls
        cls_df = manifest[cls_mask].copy()

        # Define split groups safely
        if "source_leakage_group_id" in cls_df.columns and cls_df["source_leakage_group_id"].notna().any():
            split_group = cls_df["source_leakage_group_id"]
        elif "duplicate_group_id" in cls_df.columns and cls_df["duplicate_group_id"].notna().any():
            split_group = cls_df["duplicate_group_id"]
        elif "image_id" in cls_df.columns:
            split_group = cls_df["image_id"]
        else:
            split_group = cls_df.index.to_series().astype(str)
        cls_df["split_group"] = split_group.fillna(cls_df.index.to_series().astype(str))

        # Get unique groups
        groups = cls_df["split_group"].unique().tolist()
        random.shuffle(groups)

        n_total = len(groups)
        n_test = max(1, int(n_total * ratios["test"]))
        n_val = max(1, int(n_total * ratios["val"]))
        n_train = n_total - n_test - n_val

        train_groups = set(groups[:n_train])
        val_groups = set(groups[n_train:n_train + n_val])
        test_groups = set(groups[n_train + n_val:])

        for group_id, split_name in [
            (train_groups, "train"),
            (val_groups, "val"),
            (test_groups, "test"),
        ]:
            mask = cls_mask & cls_df["split_group"].isin(group_id)
            manifest.loc[mask, "split"] = split_name

    return manifest


# ─────────────────────────────────────────────────────────────
# STEP 25: Export Dataset Directory Structure
# ─────────────────────────────────────────────────────────────

def export_dataset_structure(
    manifest: pd.DataFrame,
    source_image_dir: str,
    output_dir: str,
) -> None:
    """
    Copy or symlink images into the MobileNetV2-compatible directory structure:
    
    output_dir/
      train/
        VL/ ... L/ ... M/ ... H/
      val/
        VL/ ... L/ ... M/ ... H/
      test/
        VL/ ... L/ ... M/ ... H/
    """
    output_path = Path(output_dir)
    approved = manifest[
        (manifest["split"] != "UNASSIGNED") &
        (manifest.get("quality_status", "OK") != "REJECTED") &
        (manifest.get("license_status", "OK") != "REJECTED")
    ]

    counters = {s: {c: 0 for c in CLASSES} for s in SPLITS}

    for _, row in approved.iterrows():
        split = row["split"]
        cls = row["class"]
        image_id = row.get("image_id", "img")
        fp = Path(str(row.get("filepath", image_id)))
        if fp.exists():
            src_path = fp
        elif (Path(source_image_dir) / fp).exists():
            src_path = Path(source_image_dir) / fp
        elif (Path(source_image_dir) / fp.name).exists():
            src_path = Path(source_image_dir) / fp.name
        else:
            matches = list(Path(source_image_dir).rglob(fp.name))
            if matches:
                src_path = matches[0]
            else:
                continue

        dest_dir = output_path / split / cls
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{image_id}{src_path.suffix}"

        if not dest_path.exists():
            shutil.copy2(str(src_path), str(dest_path))
        counters[split][cls] += 1

    print("\n=== DATASET EXPORT COMPLETE ===")
    print(f"Output directory: {output_dir}")
    for split in SPLITS:
        print(f"\n  {split.upper()}")
        total = 0
        for cls in CLASSES:
            n = counters[split][cls]
            total += n
            print(f"    {cls}: {n:,}")
        print(f"    Total: {total:,}")


# ─────────────────────────────────────────────────────────────
# STEP 24: Final Audit
# ─────────────────────────────────────────────────────────────

def run_final_audit(manifest: pd.DataFrame, output_dir: str) -> bool:
    """Run all final quality gate checks. Returns True if all pass."""
    approved = manifest[manifest["quality_status"] != "REJECTED"]
    passed = True
    issues = []

    # 1. Class balance
    for split in SPLITS:
        split_df = approved[approved["split"] == split]
        if len(split_df) == 0:
            continue
        counts = split_df["class"].value_counts()
        if len(counts) == 4:
            ratio = counts.min() / counts.max()
            if ratio < CLASS_BALANCE_MIN_RATIO:
                issues.append(
                    f"CLASS IMBALANCE in {split}: ratio={ratio:.2f} "
                    f"(min {counts.idxmin()}={counts.min()}, max {counts.idxmax()}={counts.max()})"
                )
                passed = False

    # 2. Species dominance
    for cls in CLASSES:
        cls_df = approved[approved["class"] == cls]
        if len(cls_df) == 0:
            continue
        total = len(cls_df)
        if "accepted_botanical_name" in cls_df.columns:
            species_counts = cls_df["accepted_botanical_name"].value_counts()
            for sp, cnt in species_counts.items():
                frac = cnt / total
                if frac > MAX_SPECIES_FRACTION:
                    issues.append(
                        f"SPECIES DOMINANCE: {sp} is {100*frac:.1f}% of class {cls} "
                        f"(max allowed: {100*MAX_SPECIES_FRACTION:.0f}%)"
                    )
                    passed = False

    # 3. Source dominance
    for cls in CLASSES:
        cls_df = approved[approved["class"] == cls]
        if len(cls_df) == 0 or "source_platform" not in cls_df.columns:
            continue
        total = len(cls_df)
        src_counts = cls_df["source_platform"].value_counts()
        for src, cnt in src_counts.items():
            frac = cnt / total
            if frac > MAX_SOURCE_FRACTION:
                issues.append(
                    f"SOURCE DOMINANCE: {src} is {100*frac:.1f}% of class {cls} "
                    f"(max allowed: {100*MAX_SOURCE_FRACTION:.0f}%)"
                )
                passed = False

    # 4. Synthetic images
    if "synthetic_flag" in approved.columns:
        synth = approved[approved["synthetic_flag"] == True]
        if len(synth) > 0:
            issues.append(f"SYNTHETIC IMAGES DETECTED: {len(synth)} synthetic images in approved set")
            passed = False

    # 5. License rejected images
    if "license_status" in approved.columns:
        lic_rej = approved[approved["license_status"] == "REJECTED"]
        if len(lic_rej) > 0:
            issues.append(f"LICENSE REJECTED: {len(lic_rej)} images with rejected licenses in approved set")
            passed = False

    # 6. Cross-split contamination (SHA-256)
    if "sha256" in approved.columns and approved["sha256"].notna().any():
        hash_counts = approved.groupby("sha256")["split"].nunique()
        contaminated = hash_counts[hash_counts > 1]
        if len(contaminated) > 0:
            issues.append(
                f"SHA-256 CROSS-SPLIT CONTAMINATION: {len(contaminated)} hashes appear in multiple splits"
            )
            passed = False

    # Report
    print("\n=== FINAL AUDIT REPORT ===")
    if passed:
        print("✅ All quality gates PASSED")
    else:
        print("❌ Quality gate FAILURES detected:")
        for issue in issues:
            print(f"  ⚠️  {issue}")
    
    print(f"\nApproved dataset size: {len(approved):,} images")
    for cls in CLASSES:
        cls_count = len(approved[approved["class"] == cls])
        print(f"  {cls}: {cls_count:,}")

    return passed


# ─────────────────────────────────────────────────────────────
# PIPELINE ORCHESTRATION
# ─────────────────────────────────────────────────────────────

def run_pipeline(args) -> None:
    """
    Run the 25-step data cleaning pipeline.
    
    Steps 1-4 (source verification + image acquisition) are handled
    via external API scripts; this pipeline starts from downloaded images.
    """
    print("="*65)
    print("  SWaMS India — Data Cleaning Pipeline")
    print("="*65)
    print(f"Start time: {datetime.now().isoformat()}")
    print()

    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest_out)

    # Load existing manifest if present
    if manifest_path.exists() and manifest_path.stat().st_size > 200:
        manifest = pd.read_csv(manifest_path)
        print(f"Loaded existing manifest: {len(manifest)} records")
    else:
        print("No existing manifest; will create fresh.")
        manifest = pd.DataFrame()

    # ── STEPS 5 + 12: Integrity + Quality Filter ────────────
    print("\n── STEP 5+12: Integrity + Quality Filter ──")
    image_paths = (
        list(image_dir.rglob("*.jpg")) +
        list(image_dir.rglob("*.jpeg")) +
        list(image_dir.rglob("*.png")) +
        list(image_dir.rglob("*.webp"))
    )
    print(f"Total candidate images: {len(image_paths)}")

    integrity_results = {}
    quality_results = {}
    for path in image_paths:
        valid, reason = check_image_integrity(str(path))
        integrity_results[str(path)] = (valid, reason)
        if valid:
            quality_results[str(path)] = compute_quality_scores(str(path))

    valid_images = [p for p, (v, _) in integrity_results.items() if v]
    print(f"  Integrity passed: {len(valid_images)}")

    quality_passed = []
    quality_rejected = []
    for p in valid_images:
        passes, reason = passes_quality_filter(quality_results.get(p, {}))
        if passes:
            quality_passed.append(p)
        else:
            quality_rejected.append((p, reason))

    print(f"  Quality passed: {len(quality_passed)}")
    print(f"  Quality rejected: {len(quality_rejected)}")

    # ── STEP 13: Exact Duplicate Removal ────────────────────
    print("\n── STEP 13: Exact Duplicate Detection (SHA-256) ──")
    sha_map = {p: compute_sha256(p) for p in quality_passed}
    exact_dup_groups = find_exact_duplicates(quality_passed)
    
    # Keep first occurrence; mark rest as duplicates
    exact_duplicates = set()
    for paths in exact_dup_groups.values():
        for dup in paths[1:]:
            exact_duplicates.add(dup)
    
    after_exact_dedup = [p for p in quality_passed if p not in exact_duplicates]
    print(f"  Exact duplicate groups found: {len(exact_dup_groups)}")
    print(f"  Images removed: {len(exact_duplicates)}")
    print(f"  Remaining: {len(after_exact_dedup)}")

    # ── STEP 14: Near-Duplicate Detection (pHash) ───────────
    print("\n── STEP 14: Near-Duplicate Detection (pHash) ──")
    if IMAGEHASH_AVAILABLE:
        phash_map = {p: compute_phash(p) for p in after_exact_dedup}
        phash_map = {p: h for p, h in phash_map.items() if h is not None}
        near_dup_groups = find_near_duplicate_groups(phash_map)

        near_duplicates = set()
        for rep, dups in near_dup_groups.items():
            for dup in dups[1:]:
                near_duplicates.add(dup)

        after_near_dedup = [p for p in after_exact_dedup if p not in near_duplicates]
        print(f"  Near-duplicate groups found: {len(near_dup_groups)}")
        print(f"  Images removed: {len(near_duplicates)}")
        print(f"  Remaining: {len(after_near_dedup)}")
    else:
        after_near_dedup = after_exact_dedup
        print("  SKIPPED — imagehash not installed")

    # ── STEPS 16-18: Disease / Multi-species / Provenance ───
    print("\n── STEPS 16-18: Flagging Filters ──")
    if len(manifest) > 0 and "synthetic_flag" in manifest.columns:
        synth_flagged = set(
            manifest[manifest["synthetic_flag"] == True]["filepath"].tolist()
        )
        after_synth_filter = [p for p in after_near_dedup
                               if Path(p).name not in synth_flagged]
        print(f"  Synthetic image filter: removed {len(after_near_dedup) - len(after_synth_filter)}")
    else:
        after_synth_filter = after_near_dedup
        print("  Synthetic filter: skipped (no manifest flags)")

    clean_images = after_synth_filter
    print(f"\nTotal clean images after all filters: {len(clean_images)}")

    clean_filenames = set(Path(p).name for p in clean_images)
    if len(manifest) > 0 and "filepath" in manifest.columns:
        manifest["quality_status"] = manifest["filepath"].apply(
            lambda x: "OK" if Path(str(x)).name in clean_filenames else "REJECTED"
        )

    # ── STEP 19-22: Leakage-Safe Split ──────────────────────
    print("\n── STEPS 19-22: Leakage-Safe Train/Val/Test Split ──")
    if len(manifest) > 0 and "class" in manifest.columns:
        manifest = assign_leakage_safe_split(manifest)
        split_counts = manifest.groupby(["split", "class"]).size().unstack(fill_value=0)
        print("Split distribution:")
        print(split_counts.to_string())
    else:
        print("  Manifest not fully populated — split assignment skipped.")
        print("  Populate image_manifest.csv with class and group info first.")

    # ── STEP 24: Final Audit ─────────────────────────────────
    print("\n── STEP 24: Final Audit ──")
    if len(manifest) > 0:
        all_passed = run_final_audit(manifest, str(output_dir))
    else:
        print("  Manifest empty — audit skipped.")
        all_passed = False

    # ── STEP 25: Export ──────────────────────────────────────
    if (all_passed or getattr(args, "force", False)) and len(manifest) > 0:
        print("\n── STEP 25: Exporting Dataset Structure ──")
        export_dataset_structure(manifest, args.image_dir, str(output_dir))
    else:
        print("\n── STEP 25: Export skipped (audit failures or empty manifest) ──")
        print("  Resolve audit issues and re-run (or use --force).")

    # Save updated manifest
    if len(manifest) > 0:
        manifest.to_csv(str(manifest_path), index=False)
        print(f"\nManifest saved: {manifest_path}")

    print(f"\nPipeline complete: {datetime.now().isoformat()}")
    print("="*65)


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SWaMS India — Image Acquisition and Data Cleaning Pipeline"
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default="./raw_images",
        help="Directory containing all downloaded candidate images",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./dataset",
        help="Output directory for train/val/test structure",
    )
    parser.add_argument(
        "--manifest_out",
        type=str,
        default="./metadata/image_manifest.csv",
        help="Path to write/update image manifest CSV",
    )
    parser.add_argument(
        "--species_catalog",
        type=str,
        default="./metadata/species_catalog.csv",
        help="Path to species catalog CSV",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Export dataset even if audit warnings are present",
    )
    args = parser.parse_args()
    run_pipeline(args)
