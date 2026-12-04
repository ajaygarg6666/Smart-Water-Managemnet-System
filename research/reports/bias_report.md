# SWaMS India — Bias Report
**Version:** 1.0  
**Date:** October 2026  
**Purpose:** Define, detect, and mitigate all identified dataset and model biases

---

## 1. Overview

A plant image classifier trained on a biased dataset will learn the wrong signals. For SWaMS India, where the model's output directly influences irrigation decisions, bias can cause systematic under- or over-watering of plant groups.

This report defines every bias type identified in the prompt (§50), the test to detect it, and the mitigation strategy.

---

## 2. Species Bias

### Definition
The model memorises specific species rather than learning generalisable water-use visual characteristics. If the model performs well on species seen during training but poorly on unseen species, it has learned species identity rather than the underlying morphological proxy.

### Detection Test
Run **Unseen Species Test** (defined in `leakage_report.md §4.1`):

```
Test accuracy on unseen species — all species withheld from training.

Expected: accuracy drops somewhat (species generalisation is imperfect)
Danger sign: accuracy drops by >20 percentage points vs. standard test
```

Also run Grad-CAM on:
- Training species → check heatmaps focus on leaves/canopy/morphology
- Unseen species → compare attention patterns

### Mitigation
- Ensure no single species >10% of any class
- Diverse taxa per class (target ≥ 20 taxa/class)
- Include visually similar species in different water-need classes
- Report Unseen Species Test separately from standard test

---

## 3. Source Bias

### Definition
The model detects the image source (iNaturalist photo style, Kaggle dataset artifacts, Wikimedia botanical illustration style) rather than plant characteristics.

### Detection Test
Run **Source-Held-Out Test** (defined in `leakage_report.md §4.2`):

```
Train on: GBIF + iNaturalist + Wikimedia
Test on:  Held-out source (Kaggle or Pl@ntNet)

Standard test accuracy:     X%
Source-held-out accuracy:   Y%
Source bias gap = X - Y
```

Danger sign: gap > 10 percentage points.

### Mitigation
- Mix images from ≥ 3 independent sources per class
- No single source > 40% of any class
- Avoid including sources with strong visual style artifacts (watermarks, borders)
- Apply colour jitter augmentation to reduce style dependency

---

## 4. Geographic / Background Bias

### Definition
The model associates environmental backgrounds (sandy desert = VL, green tropical = H) rather than the plant itself.

Example failure: A Rajasthan desert background → predicts VL regardless of which plant is shown.

### Detection Test
- Manually collect or create test images of M/H plants photographed in arid backgrounds
- Collect test images of VL plants photographed in lush backgrounds
- Compare prediction distribution: do background-switched images flip class?

### Grad-CAM check
For a sample of images, verify that Grad-CAM heatmaps focus on the plant, NOT on:
- Background soil colour
- Background vegetation
- Sky region
- Pots or containers

### Mitigation
- Balanced geographic representation (track `state` and `agro_climatic_zone` in manifest)
- Ensure VL taxa have some images from non-desert contexts (campus/nursery)
- Ensure H taxa have some images from diverse backgrounds
- Record `indoor_outdoor` and `background_complexity` in image manifest

---

## 5. Background Object Bias

### Definition
The model correlates class with objects in the background that are unrelated to plant water-use:
- Pots (VL because cacti are often potted)
- Walls or buildings
- Soil texture
- Presence of water bodies → H

### Detection Test
- Run Grad-CAM on ≥ 20 images per class
- Manually score: does the heatmap focus primarily on the plant or the background?
- Record % of images where background receives >50% of attention

Danger threshold: >25% of images show background-dominant Grad-CAM.

### Mitigation
- Include diverse backgrounds for every class
- Include potted VL plants AND field-grown VL plants
- Include H plants not near water bodies
- Flag images with pots/walls as `background_complexity = HIGH` in manifest

---

## 6. Camera and Image Quality Bias

### Definition
The model correlates image quality / camera type with a class:
- Professional botanical photos → certain class
- Low-resolution smartphone photos → different class

### Detection Test
- Segment images by estimated resolution / source quality
- Compare class distribution across quality tiers
- Run Grad-CAM on low- vs. high-quality images

### Mitigation
- Mix iNaturalist smartphone photos, Wikimedia professional photos, and GBIF field records per class
- Apply blur and brightness augmentation during training
- Ensure no class is dominated by a single quality tier

---

## 7. Disease and Health Bias

### Definition
The model correlates yellowing, wilting, spotted, or diseased foliage with a water-need class.

Dangerous failure mode:
- Diseased plants (often yellowing) → model predicts H (over-watered appearance)
- or predicts VL (drought-stressed appearance)

### Detection Test
- Search for diseased/stressed plant images in the dataset using `quality_flag` in manifest
- Verify PlantVillage and disease-classification Kaggle datasets are **excluded**
- Manually review 50 images per class for disease presence

### Mitigation
- PlantVillage: **EXCLUDED** (see `source_catalog.csv` SRC-005)
- Flag suspected diseased images as `quality_flag = DISEASE_SUSPECTED`
- Exclude diseased images from core training set
- Keep a small separate disease test set to verify model is not triggered by disease

---

## 8. Season Bias

### Definition
The model correlates seasonal plant state with class:
- Deciduous plants without leaves → predicted as VL (desert species often bare)
- Flowering plants → predicted as M/H

### Detection Test
- Check `season` and `date_taken` fields in manifest
- Verify class distribution does not strongly correlate with season
- For deciduous species (Cassia fistula, Dalbergia sissoo), verify images from different seasons are balanced

### Mitigation
- Track `season` in image manifest
- Ensure deciduous species (L/VL) have images from both leafy and bare states
- Do not use only leaf-off images for deciduous L/VL species

---

## 9. Taxonomic Leakage Bias

### Definition
The model learns that a specific species (e.g., Rose) → H, rather than learning the visual characteristics associated with H water need. If all H images are predominantly Rose, the model may simply be a Rose detector.

### Detection Test
- Compute per-species image count per class (track in `class_balance_report.csv`)
- No single species should account for >10% of a class
- Run confusion matrix stratified by species to identify species domination

### Mitigation
- Cap per-species images at 10% of class count
- Ensure ≥ 20 taxa per class
- Report per-species distribution in dataset statistics

---

## 10. Bias Audit Checklist

```
Pre-training bias checks:
[ ] Species distribution per class verified (no species >10%)
[ ] Source distribution per class verified (no source >40%)
[ ] Geographic distribution verified (all major Indian zones represented)
[ ] Disease images excluded from core set
[ ] Seasonal diversity checked for deciduous species
[ ] Background diversity checked per class
[ ] image_manifest.csv fully populated with background_complexity, watermark_flag

Post-training bias checks:
[ ] Grad-CAM reviewed for ≥ 20 images per class
[ ] % background-dominant Grad-CAM < 25% per class
[ ] Unseen species test run and reported separately
[ ] Source-held-out test run and gap reported
[ ] Class distribution by season reported
[ ] Class distribution by geographic region reported
[ ] Per-species accuracy matrix computed
```

---

## 11. Bias Report Statistics Template

*To be populated after model training:*

| Bias Check | Result | Threshold | Pass/Fail |
|---|---|---|---|
| Max species share per class | — | < 10% | — |
| Max source share per class | — | < 40% | — |
| Unseen species test accuracy | — | Report only | — |
| Unseen species gap vs. standard | — | < 20 pp | — |
| Source-held-out gap | — | < 10 pp | — |
| Background-dominant Grad-CAM fraction | — | < 25% | — |
| Disease images in final dataset | — | 0 | — |
| Geographic zones represented | — | ≥ 8 zones | — |
| Deciduous species seasonal balance | — | Both states present | — |

---

## 12. References

- Prompt §50 — Major Dataset Biases to Test
- Prompt §49 — Explainability (Grad-CAM)
- Prompt §29 — Disease Dataset Warning
- Prompt §33 — Unseen Species Test
- Prompt §34 — Source-Generalization Test
- `reports/leakage_report.md`
- `reports/quality_report.md`
