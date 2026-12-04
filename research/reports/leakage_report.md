# SWaMS India — Data Leakage Prevention Report
**Version:** 1.0  
**Date:** October 2026  
**Purpose:** Define and enforce leakage-safe train/validation/test splitting

---

## 1. Why Leakage Prevention is Critical

Data leakage in image classification creates a model that appears to perform well on test data but fails in real-world deployment. For SWaMS India this is especially dangerous because:

- The downstream irrigation system will make real water-distribution decisions based on model output
- A leaked model would give falsely optimistic performance metrics
- Leakage could hide systematic failures (e.g., source-style detection, duplicate memorisation)

---

## 2. Leakage Definitions

The following situations constitute data leakage and are strictly prevented:

| Leakage Type | Description | Prevention |
|---|---|---|
| **Exact image leakage** | Same image file in train AND test | SHA-256 hash grouping before split |
| **Near-duplicate leakage** | Crop/resize/re-encode of same image in train AND test | pHash grouping before split |
| **Same observation leakage** | Two images from same observation event in different splits | Group by `source_record_id` |
| **Same photographer session** | Multiple photos from same camera session across splits | Group by `creator` + `date_taken` |
| **Cross-source duplicate leakage** | Same photo on GBIF and Kaggle, one in train/one in test | Cross-platform pHash deduplication before split |
| **URL alias leakage** | Same image served under different URLs | Deduplicate by content (SHA-256), not URL |

---

## 3. Group-Level Splitting Protocol

**The split is ALWAYS performed at GROUP level, never at image level.**

### Group definitions:

```
duplicate_group_id  =  all images that are exact or near-duplicates of each other
                        (same or pHash distance ≤ 8)

source_leakage_group_id  =  all images from the same observation/session/photographer
                              that should always travel together to the same split
```

### Split algorithm:

```python
# Pseudocode — see train_mobilenetv2.py for implementation
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

manifest = pd.read_csv("metadata/image_manifest.csv")

# Step 1: Assign primary group = duplicate_group_id (fallback = image_id)
manifest["split_group"] = manifest["duplicate_group_id"].fillna(manifest["image_id"])

# Step 2: Override with source_leakage_group_id where available
mask = manifest["source_leakage_group_id"].notna()
manifest.loc[mask, "split_group"] = manifest.loc[mask, "source_leakage_group_id"]

# Step 3: Stratified group split (class-balanced)
gss_trainval_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
gss_train_val = GroupShuffleSplit(n_splits=1, test_size=0.15/0.85, random_state=42)

# Perform split at group level, stratified by class
# ... (full implementation in data_pipeline.py)
```

---

## 4. Special Test Set Leakage Rules

### 4.1 Unseen Species Test Set

Purpose: Test whether MobileNetV2 generalises across species or memorises specific taxa.

Protocol:
- Select ≥ 3 species per class to be **entirely withheld from training**
- These species may not appear in train OR validation sets
- Evaluate on this set separately; report results separately
- Do NOT use this set for hyperparameter tuning

Candidate withheld species (to be finalised at split time):

| Class | Candidate withheld species |
|-------|---------------------------|
| VL | Agave americana (or Opuntia) |
| L | Tamarindus indica (or Plumeria rubra) |
| M | Samanea saman (or Zinnia elegans) |
| H | Heliconia (once H class is expanded) |

### 4.2 Source-Held-Out Test Set

Purpose: Detect source/style leakage (model learning to identify image platform rather than plant).

Protocol:
- Select one image source to be entirely withheld from training and validation
- Train on: GBIF + iNaturalist + Wikimedia
- Test (source-held-out) on: Kaggle-verified subset OR Pl@ntNet
- Compare performance on standard test vs. source-held-out test
- A large gap indicates source-style leakage

---

## 5. Augmentation Leakage Prevention

**Augmentation is applied ONLY after the split.**

```
❌ WRONG:
   images → augment → deduplicate → split
   (augmented images from same original can appear in both train and test)

✅ CORRECT:
   images → deduplicate → split → augment(train only)
```

Augmented copies are:
- Never counted as independent dataset images
- Never placed in validation or test sets
- Only generated in-memory during training (via transforms pipeline)

---

## 6. Leakage Audit Checklist

```
Pre-split:
[ ] SHA-256 hashes computed for all candidate images
[ ] pHash computed for all candidate images
[ ] Exact duplicates grouped and deduplicated
[ ] Near-duplicates (Hamming ≤ 8) grouped
[ ] Cross-source pHash comparison completed
[ ] source_record_id populated for all GBIF/iNaturalist images
[ ] duplicate_group_id assigned to all images
[ ] source_leakage_group_id assigned where applicable

Post-split:
[ ] Verify zero SHA-256 collisions across train/val/test
[ ] Verify zero pHash near-duplicates across train/val/test
[ ] Verify no taxon in both train AND unseen-species test set
[ ] Verify no source in both train AND source-held-out test set
[ ] Augmentation only applied to train set
[ ] split_manifest.csv populated with split assignments
```

---

## 7. Leakage Statistics Template

*To be populated after split execution:*

| Check | Result |
|-------|--------|
| SHA-256 duplicates across train/test | 0 required |
| pHash near-duplicates across train/test | 0 required |
| Taxa shared between train and unseen-species test | 0 required |
| Sources shared between train and source-held-out | 0 required |
| Images augmented before split | 0 required |
| Split executed at group level | CONFIRMED |

---

## 8. References

- Prompt §32 — Data Leakage Prevention rules
- Prompt §33 — Unseen Species Test
- Prompt §34 — Source-Generalization Test
- Prompt §41 — Train/Validation/Test Split specification
