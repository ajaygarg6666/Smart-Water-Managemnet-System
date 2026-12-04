# SWaMS India — Quality Report
**Version:** 1.0  
**Date:** October 2026  
**Status:** Framework defined — to be populated post image acquisition

---

## 1. Purpose

This report documents image quality standards, per-image quality scoring methodology, and quality-gate thresholds for the SWaMS India Plant Water-Need Dataset.

---

## 2. Image Quality Criteria

Every image in the candidate pool is assessed on the following metrics before admission to the core dataset:

### 2.1 Rejection Criteria (Automatic)

| Criterion | Test | Threshold | Action |
|-----------|------|-----------|--------|
| Corrupt file | PIL open test | Exception raised | REJECT |
| Unreadable / truncated | File byte check | Incomplete header | REJECT |
| Extreme blur | Laplacian variance | < 50 | REJECT |
| Very low resolution | Min dimension | < 150 px | REJECT |
| Screenshot | EXIF software field / source flag | Detected | REJECT |
| Collage / multi-frame | Aspect ratio + edge detection | Unusual multi-region | REJECT |
| Severe watermark | Text/logo detection | >5% area | REJECT |
| Text-dominated | Text pixel fraction | >20% area | REJECT |
| AI-generated / synthetic | Source flag + metadata | AI origin detected | REJECT |
| Exact duplicate | SHA-256 hash | Collision | REJECT (keep one) |

### 2.2 Quality Scoring (Soft Criteria)

Each retained image receives the following scores (0–100):

| Score Field | Method | Good Range | Flag Range |
|------------|--------|-----------|-----------|
| `blur_score` | Laplacian variance | > 200 | 50–200 (soft warn) |
| `brightness_score` | Mean pixel luminance | 40–220 | < 40 or > 220 |
| `contrast_score` | Std of pixel luminance | > 20 | < 20 |
| `occlusion` | Manual / heuristic | < 30% | > 50% |
| `background_complexity` | Edge density | Moderate | Very high / very low |

### 2.3 Manual Verification Flags

| Flag | Meaning | Action |
|------|---------|--------|
| `multi_plant_flag` | Multiple dominant plant species visible | Manual review; may exclude |
| `watermark_flag` | Partial watermark detected | Manual review; may exclude |
| `text_flag` | Significant text overlay | Manual review; may exclude |
| `synthetic_flag` | Suspected AI/synthetic image | REJECT from core training |
| `human_verified` | Manually reviewed by human annotator | Required for MEDIUM+ confidence taxa |

---

## 3. Near-Duplicate Detection Methodology

### Step 1: Exact Duplicate Removal
- Compute SHA-256 hash of each image file
- Group by hash; retain one representative per group
- Record all duplicates in `metadata/duplicate_groups.csv`

### Step 2: Near-Duplicate Detection
- Compute perceptual hash (pHash) for each image using `imagehash` library
- Hamming distance threshold: ≤ 8 bits = near-duplicate
- Also compute dHash and aHash as cross-check
- Near-duplicates flagged for manual review before exclusion

### Step 3: Cross-Source Deduplication
- Same pHash computed across images from different sources (GBIF, iNaturalist, Wikimedia, Kaggle, Roboflow)
- Same photograph uploaded to multiple platforms must count as ONE image
- Retain image from highest-authority source

```python
# Example near-duplicate detection (to be run during pipeline)
import imagehash
from PIL import Image
from pathlib import Path

def compute_phash(image_path: str) -> str:
    img = Image.open(image_path).convert("RGB")
    return str(imagehash.phash(img))

def hamming_distance(hash1: str, hash2: str) -> int:
    h1 = imagehash.hex_to_hash(hash1)
    h2 = imagehash.hex_to_hash(hash2)
    return h1 - h2  # returns Hamming distance

NEAR_DUPLICATE_THRESHOLD = 8  # bits
```

---

## 4. Resolution and Format Standards

| Parameter | Minimum | Preferred | Maximum (before resize) |
|-----------|---------|-----------|------------------------|
| Width     | 150 px  | ≥ 300 px  | No limit (resize on load) |
| Height    | 150 px  | ≥ 300 px  | No limit |
| Format    | JPEG / PNG / WEBP | JPEG / PNG | — |
| Colour space | RGB (converted) | RGB | — |

All images are resized to 224×224 by the training pipeline (via `transforms.Resize`). Original files are preserved at original resolution in the dataset.

---

## 5. Plant Visibility Standards

### Preferred image types (per prompt §27):
- Whole plant in natural outdoor environment
- Leaves / foliage close-up
- Stem / branch with foliage
- Flowers (useful for species identity confirmation)
- Garden / campus / roadside landscaping context
- Partial plant (if species identifiable)

### Excluded image types (per prompt §28):
- Plant too small to identify (< 5% of frame)
- Multiple dominant species without clear primary subject
- Heavily obstructed by other vegetation
- Indoor studio/white-background only (if unrepresentative)
- Plant disease images from disease-classification datasets

---

## 6. Quality Gate Summary

```
Pre-training quality gate — ALL must be satisfied:

[ ] No corrupt or unreadable images in final dataset
[ ] No images below minimum resolution (150 px min dimension)
[ ] No extreme blur images (Laplacian < 50) in final set
[ ] No AI-generated/synthetic images in core training set
[ ] Exact duplicates removed (SHA-256 verified)
[ ] Near-duplicates removed (pHash Hamming ≤ 8)
[ ] Cross-source duplicates resolved
[ ] Watermark flag < 5% of final dataset
[ ] Multi-plant flag < 10% of final dataset (with review)
[ ] All quality scores populated in image_manifest.csv
```

---

## 7. Quality Statistics Template

*To be populated after image acquisition:*

| Metric | Value |
|--------|-------|
| Total candidate images acquired | — |
| Rejected (corrupt/unreadable) | — |
| Rejected (resolution too low) | — |
| Rejected (extreme blur) | — |
| Rejected (watermark/text) | — |
| Rejected (AI/synthetic) | — |
| Rejected (wrong species) | — |
| Rejected (unverified license) | — |
| Exact duplicates removed | — |
| Near-duplicates removed (pHash) | — |
| Cross-source duplicates resolved | — |
| Final retained images | — |
| Final retention rate | — % |

---

## 8. Tools Referenced

| Tool | Purpose | Library |
|------|---------|---------|
| PIL/Pillow | Image read, format check, resize | `pillow` |
| OpenCV | Laplacian blur score, edge detection | `opencv-python` |
| imagehash | pHash, dHash, aHash computation | `imagehash` |
| hashlib | SHA-256 exact duplicate detection | Python stdlib |
| pandas | Manifest management | `pandas` |
