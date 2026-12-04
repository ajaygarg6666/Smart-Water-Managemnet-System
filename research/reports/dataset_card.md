# SWaMS India Plant Water-Need Dataset — Dataset Card
**Version:** 1.0  
**Date:** October 2026  
**Dataset Name:** SWaMS_India_Plant_Water_Dataset  
**Project:** Smart Water Management System (SWaMS) — India

---

## Overview

The **SWaMS India Plant Water-Need Dataset** is an India-focused, evidence-based plant image dataset designed for training a **MobileNetV2** classifier to predict qualitative plant water-need classes for use in a smart irrigation decision system.

### Purpose

Enable AI-assisted identification of the qualitative water requirement of common Indian landscape plants, to be used as one input to a broader IoT/sensor/ET-based smart irrigation controller.

### Classes

| Code | Name      | Description |
|------|-----------|-------------|
| VL   | Very Low  | Minimal supplemental irrigation once established; drought-adapted |
| L    | Low       | Occasional supplemental irrigation; drought-tolerant |
| M    | Moderate  | Regular irrigation required; not drought-tolerant |
| H    | High      | Frequent, substantial irrigation; moisture-dependent |

---

## Geographic Focus

**Primary:** India  
**Climatic coverage:** Arid, Semi-Arid, Hot-Dry, Sub-Humid, Humid, Tropical, Coastal, Mountain/Cold  
**Agro-climatic zones:** Based on Planning Commission of India / GRIHA 15-zone framework

---

## Classification Methodology

### Primary Framework

SWaMS India uses its own evidence-based classification methodology, NOT WUCOLS or any other external standard.

**Evidence hierarchy:**
1. **Tier 1:** Indian government institutional sources (CPWD, GRIHA, ICAR, BSI)
2. **Tier 2:** Peer-reviewed Indian/international scientific literature (with geographic caveats)
3. **FAO-56:** Used for the downstream irrigation calculation layer only

**WUCOLS** is used as a cross-check and comparison reference only. It is not the labeling authority for this dataset. See `research/wucols_crosscheck.md`.

### Label Assignment

Labels are derived from an evidence matrix for each taxon. Required minimum:
- **HIGH_CONFIDENCE:** ≥2 independent Indian sources + quantitative evidence OR ≥3 institutional/peer-reviewed sources
- **MEDIUM_CONFIDENCE:** 1–2 Indian sources with qualitative evidence + supporting climate logic
- **UNRESOLVED:** Insufficient evidence — excluded from core training set

Labels are **never** derived from:
- Visual appearance
- Nursery/garden descriptions
- AI guesses
- Social media
- Kaggle or Roboflow labels

---

## Dataset Composition (Target)

| Class | Taxa (target) | Images (target) |
|-------|--------------|-----------------|
| VL    | 20–30+       | 1,500–2,000     |
| L     | 20–30+       | 1,500–2,000     |
| M     | 20–30+       | 1,500–2,000     |
| H     | 20–30+       | 1,500–2,000     |
| **Total** | **80–120+** | **6,000–8,000** |

Current approved HIGH/MEDIUM-confidence taxa: **35** (as of v1.0 research phase)

---

## Image Sources

| Source | Type | License Note |
|--------|------|-------------|
| GBIF | Biodiversity occurrence + images | CC0/CC BY (data); verify per image |
| iNaturalist | Field photographs | Varies per observation; verify per image |
| Wikimedia Commons | Open media | Varies per file; verify per file |
| Pl@ntNet | Field photographs | CC BY-SA 2.0 default; verify API terms |
| Kaggle (verified only) | Supplementary | Dataset-level license; verify each |
| Roboflow Universe (verified only) | Supplementary | Project-level license; verify each |

> All image licenses are verified and recorded at the individual image level. See `metadata/image_manifest.csv`.

---

## Metadata

All metadata is stored in `metadata/`:
- `species_catalog.csv` — taxonomy, classification, evidence summary per taxon
- `image_manifest.csv` — per-image provenance, license, quality, geographic data
- `source_catalog.csv` — all data sources evaluated
- `water_use_evidence.csv` — individual evidence records per taxon-source pair
- `duplicate_groups.csv` — exact and near-duplicate records
- `excluded_images.csv` — all rejected images with reasons
- `split_manifest.csv` — train/val/test assignment per image
- `class_balance_report.csv` — distribution statistics

---

## Train/Validation/Test Split

| Split | Proportion | Notes |
|-------|------------|-------|
| Train | 70% | Used for model training |
| Validation | 15% | Used for hyperparameter tuning |
| Test | 15% | Final evaluation only |

Split is performed:
- **After** duplicate detection
- **After** label verification
- At **group level** (observation/photographer/session) to prevent leakage
- With class and taxon balance consideration

Special test sets:
- **Unseen Species Test:** Species held out of training to test generalization
- **Source-Held-Out Test:** Images from a held-out source to detect source bias

---

## Known Limitations

1. **Photograph ≠ water requirement.** The classifier learns a visual proxy of plant identity/morphology, not direct water measurement. VL/L/M/H are qualitative priors, not litres/day.

2. **H class evidence gap.** As of v1.0, the H class has fewer high-confidence taxa than VL/L/M. Further evidence collection for moisture-demanding ornamentals (Lotus, Heliconia, Banana landscape use) is required before training.

3. **Establishment vs. mature plant.** Several species (Ficus, Delonix, Dalbergia) have different water requirements when young vs. established. Images are labeled for the mature/established landscape context where possible.

4. **Seasonal variation.** Some species (Dahlia) have season-specific water requirements. Season metadata is captured where available.

5. **Regional variation.** The same species may behave differently in Kerala vs. Rajasthan. Labels reflect the most supportable Indian landscape default. Regional evidence is recorded in the evidence matrix.

6. **Non-Indian species.** Several widely cultivated but non-native Indian landscape plants are included with india_status = COMMONLY_CULTIVATED or ORNAMENTAL_INTRODUCED. Their classification is based on Indian landscape evidence, not their region of origin.

7. **No quantitative output.** This classifier does not output litres, mm, or Kc values. It outputs VL/L/M/H + confidence only.

---

## Intended Use

- One input component to the SWaMS India smart irrigation decision system
- Research into AI-assisted plant water classification for Indian conditions
- Baseline for future expansion to additional Indian plant categories
- Educational/awareness tool for sustainable landscaping in India

---

## Prohibited Use

- Do NOT use this dataset to directly command irrigation volumes without combining with sensor/ET data
- Do NOT treat VL/L/M/H as litres-per-day estimates
- Do NOT use to label species not in the approved species catalog without completing the evidence matrix
- Do NOT redistribute images without honoring individual image licenses
- Do NOT combine with AI-generated plant images in the core training set
- Do NOT use for plant disease diagnosis

---

## Known Biases

| Bias Type | Description | Mitigation |
|-----------|-------------|-----------|
| Species bias | Some species heavily photographed in iNaturalist | Max 10% per species per class cap |
| Source bias | iNaturalist/GBIF style differences | Source-held-out test set |
| Geographic bias | North India better photographed than Northeast/Islands | Active geographic diversity target |
| Background bias | Desert backgrounds may correlate with VL | Diverse background requirement |
| Camera bias | Professional botanical photos vs. smartphone shots | Mix of source types encouraged |
| Disease bias | Diseased plants may correlate with H class | PlantVillage excluded; disease-flag in manifest |
| Season bias | Deciduous species in leaf-loss state | Season metadata captured |

---

## Ethics Statement

- All image licenses are individually verified before inclusion
- No copyrighted images included without verified reuse rights
- No AI-generated images in core training set
- All classifications are traceable to primary Indian institutional or peer-reviewed sources
- Uncertainty is explicitly documented; unverified species excluded from training

---

## Citation

If using this dataset, please cite:

```
SWaMS India Plant Water-Need Dataset, Version 1.0 (2026).
An India-focused evidence-based plant image dataset for qualitative water-need 
classification (VL/L/M/H) using MobileNetV2.
Smart Water Management System (SWaMS) Research Project.
Classification methodology based on CPWD, GRIHA, ICAR, and BSI evidence.
```

---

## Contacts and Governance

Dataset Curation Lead: SWaMS India Research Team  
Taxonomy Authority: Kew Gardens POWO  
Water-Use Evidence Authority: CPWD / GRIHA / ICAR ecosystem  
Version: 1.0  
Status: Research Phase (evidence collection complete; image acquisition in progress)
