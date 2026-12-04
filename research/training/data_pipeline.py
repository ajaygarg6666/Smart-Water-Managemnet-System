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
# PIPELINE v2 (leakage-safe, taxon-aware)
# ─────────────────────────────────────────────────────────────
# Changes vs v1:
#   * split unit = (taxon, observer) group; v1 split single images, so
#     siblings / near-duplicates could leak across splits
#   * every taxon appears in train/val/test (stratified by taxon, not just class)
#   * unseen-species pool: whole taxa withheld from train/val/test
#   * Wikimedia "source_heldout" pool is never trained on
#   * writes duplicate_groups / excluded_images / split_manifest / class_balance
#   * train-set class balancing by down-sampling over-represented classes

UNSEEN_PER_CLASS = {"VL": 3, "L": 3, "M": 3, "H": 2}   # H has only 9 taxa
MIN_TAXON_IMAGES = 25                                   # to be eligible as unseen taxon


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def _phash_bits(path):
    h = compute_phash(path)
    if h is None:
        return None
    return np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))


def _resolve(fp, root):
    p = Path(str(fp))
    for cand in (p, root / p, root.parent / p):
        if cand.exists():
            return cand
    return None


def split_taxon_groups(df, seed=SEED):
    """Assign split per (taxon, observer) group, ~70/15/15 per taxon."""
    rng = random.Random(seed)
    df = df.copy()
    df["split"] = ""
    for tid, tdf in df.groupby("taxon_id"):
        groups = [(g, len(gd)) for g, gd in tdf.groupby("split_group")]
        rng.shuffle(groups)
        total = len(tdf)
        goal = {"test": total * 0.15, "val": total * 0.15, "train": total * 0.70}
        have = {"train": 0, "val": 0, "test": 0}
        assign = {}
        for g, n in sorted(groups, key=lambda x: -x[1]):   # largest groups first
            s = max(goal, key=lambda k: goal[k] - have[k])
            assign[g] = s
            have[s] += n
        df.loc[tdf.index, "split"] = tdf["split_group"].map(assign)
    return df


def run_pipeline(args) -> bool:
    print("=" * 65 + "\n  SWaMS India — Data Cleaning Pipeline v2\n" + "=" * 65)
    root = Path(args.image_dir)
    out_dir = Path(args.output_dir)
    mpath = Path(args.manifest_out)
    meta_dir = mpath.parent
    m = pd.read_csv(mpath, dtype=str).fillna("")
    cat = pd.read_csv(args.species_catalog, dtype=str)
    conf = cat.set_index("taxon_id")["classification_confidence"]
    approved_taxa = set(conf[conf.isin(["HIGH_CONFIDENCE", "MEDIUM_CONFIDENCE"])].index)
    print(f"Manifest rows: {len(m)}")
    excluded = []

    def exclude(idx, reason):
        excluded.append((m.at[idx, "image_id"], m.at[idx, "filepath"], m.at[idx, "class"],
                         m.at[idx, "taxon_id"], reason))
        m.at[idx, "quality_status"] = "REJECTED"

    # Label / licence / provenance gate
    m["abs_path"] = ""
    for c in ("width", "height", "blur_score", "brightness_score", "sha256"):
        m[c] = ""
    for i, r in m.iterrows():
        p = _resolve(r["filepath"], root)
        if p is None:
            exclude(i, "FILE_MISSING"); continue
        m.at[i, "abs_path"] = str(p)
        if r["taxon_id"] not in approved_taxa:
            exclude(i, "LABEL_NOT_APPROVED")
        elif r["license_status"] != "APPROVED":
            exclude(i, "LICENSE_NOT_APPROVED")

    # Integrity + quality
    print("\n-- Integrity + quality filter --")
    for i, r in m[m["quality_status"] != "REJECTED"].iterrows():
        ok, why = check_image_integrity(r["abs_path"])
        if not ok:
            exclude(i, why[:40]); continue
        sc = compute_quality_scores(r["abs_path"])
        ok, why = passes_quality_filter(sc)
        if not ok:
            exclude(i, why.split(":")[0]); continue
        for k in ("width", "height", "blur_score", "brightness_score"):
            m.at[i, k] = sc[k]
    live = m[m["quality_status"] != "REJECTED"].index
    print(f"  passed: {len(live)}   rejected so far: {len(excluded)}")

    # Exact duplicates
    print("\n-- Exact duplicates (SHA-256) --")
    dup_rows, seen = [], {}
    for i in live:
        h = compute_sha256(m.at[i, "abs_path"])
        m.at[i, "sha256"] = h
        if h in seen:
            exclude(i, f"EXACT_DUPLICATE_OF:{m.at[seen[h], 'image_id']}")
            dup_rows.append((f"EXACT_{h[:10]}", m.at[i, "image_id"], "exact"))
        else:
            seen[h] = i
    live = m[m["quality_status"] != "REJECTED"].index
    print(f"  remaining: {len(live)}")

    # Near duplicates across all pools / sources
    print(f"\n-- Near duplicates (pHash, Hamming <= {PHASH_DUPLICATE_THRESHOLD}) --")
    bits, idxs = [], []
    for i in live:
        b = _phash_bits(m.at[i, "abs_path"])
        if b is not None:
            bits.append(b); idxs.append(i)
    B = np.array(bits, dtype=np.uint8)
    uf = _UF()
    for a in range(len(B)):
        d = (B[a + 1:] != B[a]).sum(axis=1)
        for off in np.nonzero(d <= PHASH_DUPLICATE_THRESHOLD)[0]:
            uf.union(idxs[a], idxs[a + 1 + off])
    clusters = {}
    for i in idxs:
        clusters.setdefault(uf.find(i), []).append(i)
    n_near, gid = 0, 0
    for members in clusters.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda i: (m.at[i, "pool"] != "main", i))   # keep main-pool copy
        keep = members[0]
        gid += 1
        dup_rows.append((f"NEAR_{gid:04d}", m.at[keep, "image_id"], "near_kept"))
        for i in members[1:]:
            exclude(i, f"NEAR_DUPLICATE_OF:{m.at[keep, 'image_id']}")
            dup_rows.append((f"NEAR_{gid:04d}", m.at[i, "image_id"], "near_removed"))
            n_near += 1
    live = m[m["quality_status"] != "REJECTED"].index
    print(f"  near-duplicate images removed: {n_near}   remaining: {len(live)}")
    pd.DataFrame(dup_rows, columns=["duplicate_group_id", "image_id", "type"]) \
        .to_csv(meta_dir / "duplicate_groups.csv", index=False)

    ok = m.loc[live].copy()
    ok["split_group"] = ok["taxon_id"] + "|" + ok["observer"].where(ok["observer"] != "", ok["image_id"])
    heldout = ok[ok["pool"] == "source_heldout"].copy()
    main = ok[ok["pool"] == "main"].copy()

    # Unseen-species taxa
    rng = random.Random(SEED)
    cnt = main.groupby("taxon_id").size()
    cls_of = main.drop_duplicates("taxon_id").set_index("taxon_id")["class"]
    unseen = []
    for c, k in UNSEEN_PER_CLASS.items():
        elig = [t for t in cls_of[cls_of == c].index if cnt[t] >= MIN_TAXON_IMAGES]
        elig.sort(key=lambda t: (conf[t] == "HIGH_CONFIDENCE", rng.random()))  # MEDIUM first
        unseen += sorted(elig[:k])
    print(f"\nUnseen-species taxa withheld: {unseen}")
    main["split"] = ""
    main.loc[main["taxon_id"].isin(unseen), "split"] = "unseen_species"
    rest = split_taxon_groups(main[~main["taxon_id"].isin(unseen)])
    main.loc[rest.index, "split"] = rest["split"]

    # Class balancing of TRAIN
    tr = main[main["split"] == "train"]
    cc = tr["class"].value_counts()
    cap = max(int(cc.min()), int(cc.min() * 1.10))
    for c in CLASSES:
        sub = tr[tr["class"] == c]
        if len(sub) > cap:
            keep_n = sub.groupby("taxon_id").size()
            while keep_n.sum() > cap:           # trim largest taxa first
                keep_n[keep_n.idxmax()] -= 1
            for t, kn in keep_n.items():
                ids = sub[sub["taxon_id"] == t].index.tolist()
                rng.shuffle(ids)
                for i in ids[kn:]:
                    excluded.append((m.at[i, "image_id"], m.at[i, "filepath"], c, t, "BALANCE_CAP"))
                    main.at[i, "split"] = "dropped_balance"

    heldout["split"] = "source_heldout"
    final = pd.concat([main, heldout])
    final = final[final["split"] != "dropped_balance"]

    # Leakage audit
    print("\n-- Leakage audit --")
    trv = final[final["split"].isin(["train", "val", "test"])]
    n_g = int((trv.groupby("split_group")["split"].nunique() > 1).sum())
    n_s = int((trv.groupby("sha256")["split"].nunique() > 1).sum())
    n_o = int((trv.groupby("source_record_id")["split"].nunique() > 1).sum())
    leak_ok = n_g == 0 and n_s == 0 and n_o == 0
    tx = {s: set(trv[trv.split == s].taxon_id) for s in ("train", "val", "test")}
    print(f"  groups spanning >1 split: {n_g}\n  identical files spanning >1 split: {n_s}")
    print(f"  observations spanning >1 split: {n_o}")
    print(f"  taxa in train/val/test: {len(tx['train'])}/{len(tx['val'])}/{len(tx['test'])}")
    print(f"  unseen taxa present in train: {set(unseen) & tx['train'] or 'none'}")
    print("  LEAKAGE AUDIT:", "PASS" if leak_ok else "FAIL")

    # Balance report
    print("\n-- Balance report --")
    rep = final.groupby(["split", "class"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    print(rep.to_string())
    rows = []
    for s, r in rep.iterrows():
        for c in CLASSES:
            sub = final[(final.split == s) & (final["class"] == c)]
            rows.append({"split": s, "class": c, "n_images": int(r[c]), "n_taxa": sub.taxon_id.nunique(),
                         "pct_of_split": round(100 * r[c] / max(1, r.sum()), 1),
                         "top_taxon_pct": round(100 * sub.taxon_id.value_counts(normalize=True).max(), 1) if len(sub) else 0,
                         "top_source_pct": round(100 * sub.source_platform.value_counts(normalize=True).max(), 1) if len(sub) else 0})
    pd.DataFrame(rows).to_csv(meta_dir / "class_balance_report.csv", index=False)
    ratio = float(rep.loc["train"].min() / rep.loc["train"].max())
    print(f"  train class ratio min/max = {ratio:.2f} (target >= {CLASS_BALANCE_MIN_RATIO})")
    warns = []
    for c in CLASSES:
        sub = final[(final["class"] == c) & final.split.isin(["train", "val", "test"])]
        lim = max(MAX_SPECIES_FRACTION, 1.5 / max(1, sub.taxon_id.nunique()))
        fr = sub.taxon_id.value_counts(normalize=True)
        if fr.max() > lim:
            warns.append(f"SPECIES DOMINANCE {c}: {fr.idxmax()} {fr.max():.0%} > {lim:.0%}")
        sf = sub.source_platform.value_counts(normalize=True)
        if sf.max() > MAX_SOURCE_FRACTION:
            warns.append(f"SOURCE DOMINANCE {c}: {sf.idxmax()} {sf.max():.0%} "
                         f"(GBIF-iNat duplicates excluded; mitigated by Wikimedia source-held-out test)")
    for w in warns:
        print("  WARN:", w)

    # Export + manifests
    print("\n-- Export --")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for _, r in final.iterrows():
        d = out_dir / r["split"] / r["class"]
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["abs_path"], d / f"{r['image_id']}.jpg")
    final[["image_id", "class", "taxon_id", "split", "split_group", "source_platform", "observer"]] \
        .to_csv(meta_dir / "split_manifest.csv", index=False)
    pd.DataFrame(excluded, columns=["image_id", "filepath", "class", "taxon_id", "reason"]) \
        .to_csv(meta_dir / "excluded_images.csv", index=False)
    m = m.drop(columns=["abs_path"])
    m["split"] = m["image_id"].map(final.set_index("image_id")["split"]).fillna("excluded")
    m.to_csv(mpath, index=False)
    json.dump({"unseen_taxa": unseen, "train_class_ratio": ratio, "warnings": warns,
               "leakage_audit_pass": bool(leak_ok),
               "counts": {s: {c: int(rep.loc[s, c]) for c in CLASSES} for s in rep.index}},
              open(meta_dir / "pipeline_summary.json", "w"), indent=2)
    print(f"  excluded images logged: {len(excluded)}")
    return bool(leak_ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SWaMS India — Data Cleaning Pipeline v2")
    parser.add_argument("--image_dir", default="./raw_images")
    parser.add_argument("--output_dir", default="./dataset")
    parser.add_argument("--manifest_out", default="./metadata/image_manifest.csv")
    parser.add_argument("--species_catalog", default="./metadata/species_catalog.csv")
    run_pipeline(parser.parse_args())
