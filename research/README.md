# SWaMS India — Plant Water-Need Dataset

**SWaMS Smart Water Management System — India**  
**Version:** 1.0 | **Date:** October 2026

---

## What Is This?

An **India-focused, evidence-based plant image dataset** and **MobileNetV2 classification pipeline** for predicting qualitative plant water-need classes (VL / L / M / H) to support smart irrigation decisions.

> The end result is a dataset that can honestly be described as:  
> *"An India-focused, evidence-based, multi-source plant image dataset designed for MobileNetV2 and intended to serve as one input to a broader IoT/ET-based smart irrigation decision system."*

---

## Classes

| Code | Name | Example Species |
|------|------|----------------|
| **VL** | Very Low | Neem, Khejri, Aloe vera, Opuntia |
| **L** | Low | Cassia fistula, Bougainvillea, Tamarind, Vetiver |
| **M** | Moderate | Hibiscus, Marigold, Mango (landscape), Mogra |
| **H** | High | Rose, Banana, Lotus, Canna, Heliconia |

---

## Classification Authority

| Authority | Role |
|-----------|------|
| **CPWD** (Central Public Works Dept) | Tier 1 — Indian landscape water-use |
| **GRIHA Council** (TERI + MoNRE, GoI) | Tier 1 — Agro-climatic zone classification |
| **ICAR** (IARI / IIHR / CAZRI / CRIDA) | Tier 1 — Quantitative irrigation research |
| **BSI** (Botanical Survey of India) | Taxonomy + native species verification |
| WUCOLS V (UC Extension) | Cross-check only — NOT Indian standard |
| FAO-56 | Downstream irrigation calculation layer only |

---

## Project Structure

```
SWaMS_India_Plant_Water_Dataset/
│
├── dataset/                  ← MobileNetV2-ready image directories
│   ├── train/  {VL, L, M, H}
│   ├── val/    {VL, L, M, H}
│   └── test/   {VL, L, M, H}
│
├── metadata/                 ← All CSV tracking files
│   ├── species_catalog.csv       52 approved taxa with evidence
│   ├── image_manifest.csv        Per-image provenance + license
│   ├── source_catalog.csv        All evaluated data sources
│   ├── water_use_evidence.csv    Evidence matrix (individual records)
│   ├── license_manifest.csv      Per-image license verification
│   ├── duplicate_groups.csv      Deduplication records
│   ├── excluded_images.csv       All rejected images + reasons
│   ├── split_manifest.csv        Train/val/test assignments
│   └── class_balance_report.csv  Distribution statistics
│
├── research/                 ← Evidence and framework documents
│   ├── india_water_use_framework.md    India-first evidence hierarchy
│   ├── species_research.md             35+ species evidence (initial)
│   ├── species_research_expansion.md   52 taxa with H-class expansion
│   ├── source_research.md              Image source evaluation
│   ├── water_label_audit.md            Label traceability audit
│   ├── wucols_crosscheck.md            WUCOLS comparison (cross-check only)
│   ├── taxonomy_audit.md               POWO verification + synonyms
│   ├── references.md                   Full reference list
│   └── acquisition_guide.md            GBIF/iNaturalist API guide
│
├── reports/                  ← Dataset documentation
│   ├── dataset_card.md            Full dataset card
│   ├── quality_report.md          Quality standards + QA methodology
│   ├── leakage_report.md          Train/test leakage prevention
│   ├── bias_report.md             Bias types + detection + mitigation
│   └── final_recommendations.md   Priority actions + quality gate
│
└── training/                 ← ML pipeline
    ├── requirements.txt           Python dependencies
    ├── config.yaml                Training configuration
    ├── train_mobilenetv2.py       Two-stage training script
    ├── evaluate.py                Full evaluation + calibration + Grad-CAM
    ├── data_pipeline.py           25-step data cleaning pipeline
    └── mobilenetv2_pipeline.ipynb Complete Jupyter notebook
```

---

## Approved Taxa Summary

| Class | High-Confidence | Medium-Confidence | Total |
|-------|----------------|-------------------|-------|
| VL    | 11 | 0 | 11 |
| L     | 10 | 5 | 15 |
| M     | 8  | 8 | 16 |
| H     | 8  | 0 | 8  |
| **Total** | **37** | **13** | **52** |

---

## Quick Start

### 1. Install dependencies
```bash
cd training
pip install -r requirements.txt
```

### 2. Acquire images (after reading acquisition_guide.md)
```bash
python data_pipeline.py \
    --image_dir ../raw_images \
    --output_dir ../dataset \
    --manifest_out ../metadata/image_manifest.csv
```

### 3. Train MobileNetV2
```bash
python train_mobilenetv2.py --config config.yaml
```

### 4. Evaluate
```bash
python evaluate.py --config config.yaml --checkpoint ./checkpoints/best.pth
```

### 5. Or use the Jupyter notebook
```bash
jupyter notebook mobilenetv2_pipeline.ipynb
```

---

## Critical Design Principles

1. **WUCOLS is NOT an Indian standard** — used only as cross-check
2. **Labels derive from CPWD / GRIHA / ICAR / BSI** — never from visual appearance
3. **MobileNetV2 output = VL/L/M/H + confidence** — NOT irrigation volume
4. **FAO-56** is the downstream irrigation calculation framework — separate module
5. **No AI-generated images** in the core training set
6. **All labels are traceable** via `metadata/water_use_evidence.csv`

---

## ⚠️ Model Output Disclaimer

```
This model predicts plant water-need class (VL/L/M/H) + confidence.

It is NOT an irrigation controller.
It is NOT a measurement of litres/day or mm/week.
It is NOT a replacement for ETo (FAO-56 evapotranspiration).

The downstream SWaMS system combines model output with:
  - IoT sensor data (soil moisture, temperature, humidity)
  - FAO-56 based ETo calculations
  - Site context (canopy density, soil type, area)

to compute actual irrigation amounts.
```
