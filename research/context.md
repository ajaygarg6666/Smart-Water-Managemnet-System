# SWaMS India — Project Context, Implementation Progress & Leftover Steps
**File:** context.md  
**Version:** 2.0  
**Date:** 17 October 2026  
**Project:** Smart Water Management System (SWaMS) — India  
**Total Files Created:** 31  
**Status:** Research ✅ | Image acquisition ✅ (v2, 5,151 images) | Data pipeline ✅ | Training ✅ | Evaluation ✅ | Generalisation ⚠️ FAILS gates | Final PDF ✅ (`reports/SWaMS_Final_Report.pdf`)

---

## 0. CURRENT STATUS (updated 17 Oct 2026) — READ THIS FIRST

Sections 4-9 below describe the plan as of the research phase and are **outdated**. What was actually done:

| Step | Result |
|---|---|
| Species catalog | 52 taxa (Step B done) |
| Acquisition (`training/acquire_images_v2.py`) | 5,151 images: iNaturalist (India first, worldwide top-up for scarce taxa), non-iNat GBIF, Wikimedia (held-out only). One photo per observation, max 5 per observer |
| Cleaning (`training/data_pipeline.py` v2) | 487 excluded; leakage audit PASS (0 groups / files / observations across splits); 41 taxa in train/val/test; 11 taxa withheld as unseen-species |
| Splits | train 2,053 · val 512 · test 524 · unseen_species 991 · source_heldout 584 |
| Training | MobileNetV2, 15 + 30 epochs (early stop 25), best = stage2 ep18 |
| Test (seen species) | bal. acc 0.754, macro-F1 0.753, ECE 0.056 after T-scaling (T = 2.437) — gates PASS |
| Unseen-species | bal. acc 0.498 (gap 26 pts, limit 20) — FAIL |
| Source-held-out (Wikimedia) | bal. acc 0.558 (gap 20 pts, limit 10) — FAIL |
| Grad-CAM | attends to plant (esp. flowers), not soil/pots; flower/season bias noted |
| Exports | `training/mobilenetv2_swams_india.onnx` + `.pt` (both verified), `training/calibration.json` |

**Known caveats:** about 44% of images are non-India (scarce ornamentals); Rosa/Chrysanthemum/Pelargonium are cultivated genus-level (casual grade); iNaturalist is 91-96% of data; the earlier 67% pilot result was inflated by split leakage (pilot kept in `pilot_v0/`).

**Run from the package root:** `python training/data_pipeline.py` → `python training/train_mobilenetv2.py --config training/config.yaml` → `python training/evaluate.py --config training/config.yaml` → `python training/make_report.py`.

**Next steps:** more species per class and more independent sources (biggest lever for generalisation); out-of-bloom photos; species-ID-then-lookup design with UNCERTAIN fallback; human verification sample; integrate with SWaMS controller.


---

## 1. WHAT THIS PROJECT IS

The SWaMS India Plant Water-Need Dataset project builds a **production-quality, India-focused plant image dataset** and **MobileNetV2 classification pipeline** that predicts one of four qualitative water-need classes for common Indian landscape plants:

| Code | Name | Meaning |
|------|------|---------|
| **VL** | Very Low | Drought-adapted; minimal supplemental irrigation once established |
| **L** | Low | Occasional supplemental irrigation; drought-tolerant |
| **M** | Moderate | Regular irrigation required |
| **H** | High | Frequent, substantial irrigation; moisture-dependent |

### How It Fits Into SWaMS

```
Plant Photo
    ↓
MobileNetV2 Classifier (this project)
    ↓  VL / L / M / H  + confidence score
    +  IoT Sensors (soil moisture, temp, humidity)
    +  FAO-56 ETo (reference evapotranspiration)
    +  Site context (area, canopy, soil type)
    ↓
SWaMS Irrigation Decision Layer
    ↓
Irrigation Amount / Duration Command
```

> ⚠️ **Critical:** The MobileNetV2 output is a **qualitative prior only** — NOT litres/day, NOT ETo, NOT an irrigation command.

---

## 2. CLASSIFICATION FRAMEWORK — KEY RULES

| Rule | Detail |
|------|--------|
| **Primary Indian authority** | CPWD, GRIHA Council, ICAR, BSI |
| **WUCOLS** | Cross-check only — NOT the Indian standard |
| **FAO-56** | Used in downstream irrigation layer only; not in image classification |
| **Label source** | Evidence matrix; never visual appearance, never nursery descriptions |
| **Confidence levels** | HIGH_CONFIDENCE (≥2 Indian sources + evidence) or MEDIUM_CONFIDENCE |
| **LOW_CONFIDENCE** | Never converted to training label |
| **AI-generated images** | Excluded from core training set |
| **Taxonomy authority** | POWO (Plants of the World Online) — Kew Gardens |

---

## 3. COMPLETE FILE INVENTORY

### 3.1 Root

| File | Size | Purpose |
|------|------|---------|
| [`README.md`](README.md) | 5.9 KB | Project overview, structure, quick-start commands |

---

### 3.2 `research/` — Evidence Layer (✅ COMPLETE)

These files form the **scientific backbone** of the project. Every training label traces back to them.

| File | Size | What It Contains | Status |
|------|------|-----------------|--------|
| [`india_water_use_framework.md`](research/india_water_use_framework.md) | 14.4 KB | The India-first classification framework. Defines the 4-tier evidence hierarchy (CPWD → GRIHA → ICAR → BSI). Explains why WUCOLS is a cross-check only. Defines 13 Indian agro-climatic zones. Establishes HIGH/MEDIUM/LOW_CONFIDENCE rules. | ✅ Complete |
| [`species_research.md`](research/species_research.md) | 55.1 KB | Primary evidence document for the first 35+ species. Per-species: accepted botanical name, local names, family, India status (NATIVE/NATURALIZED/CULTIVATED), agro-climatic zones, water-use evidence from each Indian source, final classification, confidence level. | ✅ Complete |
| [`species_research_expansion.md`](research/species_research_expansion.md) | 25.9 KB | Expansion research document. Contains: 8 new HIGH-confidence H-class taxa (Lotus, Banana, Heliconia, Canna, Anthurium, Impatiens, Chrysanthemum, Water Lily). 6 new VL/L/M taxa (Calotropis, Capparis, Salvadora, Ziziphus, Lantana, Pelargonium, Cosmos, Celosia). Updated master table of all 52 approved taxa. | ✅ Complete |
| [`source_research.md`](research/source_research.md) | 16.7 KB | Evaluation of all 15 image/data sources. For each: platform, license, authority level, duplicate risk, inclusion/exclusion decision with reasoning. | ✅ Complete |
| [`water_label_audit.md`](research/water_label_audit.md) | 24.2 KB | Traceable record of every classification decision. For each taxon: evidence summary, conflicts, final class, training approval status. This is the "chain of custody" for labels. | ✅ Complete |
| [`wucols_crosscheck.md`](research/wucols_crosscheck.md) | 7.9 KB | Side-by-side comparison of SWaMS India classifications vs. WUCOLS V. Shows: 75% agreement, 21% taxa not in WUCOLS (India-specific), 4% partial agreement with documented reasons. Confirms WUCOLS is not the Indian standard. | ✅ Complete |
| [`taxonomy_audit.md`](research/taxonomy_audit.md) | 9.0 KB | POWO verification for all 35 initial taxa. Resolves synonyms: Emblica→Phyllanthus, Vinca rosea→Catharanthus, Vetiveria→Chrysopogon, Quisqualis→Combretum, Wedelia→Sphagneticola. Lists pending verification taxa. | ✅ Complete |
| [`references.md`](research/references.md) | 6.1 KB | Complete reference list: Indian government sources (CPWD, GRIHA, ICAR, BSI), international standards (FAO-56, WUCOLS V), taxonomy databases (POWO, WFO), biodiversity platforms, key literature, and license references. | ✅ Complete |
| [`acquisition_guide.md`](research/acquisition_guide.md) | 10.4 KB | Step-by-step image acquisition guide. Contains working Python code for: GBIF API queries (India filter), iNaturalist API (Research Grade, India place_id=6681), Wikimedia Commons API. License verification logic. Per-species acquisition function. Metadata field capture requirements. | ✅ Complete — Ready to use |

---

### 3.3 `metadata/` — Data Tracking CSVs (✅ SCHEMAS COMPLETE — Data to be populated)

| File | Size | What It Contains | Status |
|------|------|-----------------|--------|
| [`species_catalog.csv`](metadata/species_catalog.csv) | 18.1 KB | **Fully populated.** 35 taxa with: taxon_id, accepted botanical name, local names in 8 Indian languages, family, genus, india_status, native regions, Indian states, agro-climatic zones, plant type, SWaMS class, confidence, evidence source count, WUCOLS comparison, POWO URL, evidence sources, label verification date. | ✅ Data populated for 35 initial taxa |
| [`water_use_evidence.csv`](metadata/water_use_evidence.csv) | 15.2 KB | **Partially populated.** Evidence matrix: per-source evidence records. Each row = one piece of evidence for one taxon. Fields: taxon_id, source, evidence type, metric, value, unit, life stage, irrigation context, summary, supports/contradicts class, evidence strength. | ✅ Populated for key taxa; expand as more species added |
| [`source_catalog.csv`](metadata/source_catalog.csv) | 6.0 KB | **Fully populated.** All 15 sources evaluated (GBIF, iNaturalist, Wikimedia, Pl@ntNet, Kaggle x3, Roboflow, CPWD, GRIHA, ICAR, WUCOLS, FAO-56, POWO, BSI) with license, authority, duplicate risk, inclusion decision. | ✅ Complete |
| [`image_manifest.csv`](metadata/image_manifest.csv) | 0.7 KB | **Header only — empty.** To be populated during image acquisition. Captures: image_id, filepath, class, taxon_id, source, creator, license, license_status, geographic data, quality scores, duplicate flags, verification status. | ⏳ Populate during acquisition |
| [`license_manifest.csv`](metadata/license_manifest.csv) | 0.3 KB | **Header only — empty.** Per-image license verification tracker. Separate from image_manifest for auditability. | ⏳ Populate during acquisition |
| [`duplicate_groups.csv`](metadata/duplicate_groups.csv) | 0.2 KB | **Header only — empty.** Records exact (SHA-256) and near (pHash) duplicate groups. Populated by `data_pipeline.py`. | ⏳ Auto-populated by data_pipeline.py |
| [`excluded_images.csv`](metadata/excluded_images.csv) | 0.1 KB | **Header only — empty.** Every rejected image with rejection reason. Auditability record. | ⏳ Auto-populated by data_pipeline.py |
| [`split_manifest.csv`](metadata/split_manifest.csv) | 0.1 KB | **Header only — empty.** Train/val/test assignment per image. Populated by `data_pipeline.py` after split. | ⏳ Auto-populated by data_pipeline.py |
| [`class_balance_report.csv`](metadata/class_balance_report.csv) | 0.2 KB | **Header only — empty.** Distribution statistics per split/class. Populated after image acquisition. | ⏳ Populate after acquisition |

---

### 3.4 `reports/` — Documentation (✅ COMPLETE)

| File | Size | What It Contains | Status |
|------|------|-----------------|--------|
| [`dataset_card.md`](reports/dataset_card.md) | 8.6 KB | Full dataset card: purpose, classes, geographic focus, classification methodology, dataset composition (targets), image sources, metadata schema, split design, known limitations (7 documented), intended use, prohibited use, known biases (7 types), ethics statement, citation format. | ✅ Complete |
| [`quality_report.md`](reports/quality_report.md) | 6.2 KB | Image quality standards: automatic rejection criteria (corrupt, blur<50, resolution<150px, watermark, AI-generated), quality scoring (blur/brightness/contrast), near-duplicate detection methodology with Python code, resolution standards, plant visibility standards, quality gate checklist, statistics template. | ✅ Complete |
| [`leakage_report.md`](reports/leakage_report.md) | 5.9 KB | 6 leakage types defined. Group-level split protocol with Python pseudocode. Unseen Species Test (≥3 species per class withheld). Source-Held-Out Test (one source withheld from training). Augmentation ordering (split BEFORE augmentation). Leakage audit checklist. | ✅ Complete |
| [`bias_report.md`](reports/bias_report.md) | 8.5 KB | 9 bias types: species memorization, source style, geographic/background, background objects, camera quality, disease/health, season, taxonomic leakage. Each with: definition, detection test (including Grad-CAM checks), mitigation strategy. Bias audit checklist. Statistics template. | ✅ Complete |
| [`final_recommendations.md`](reports/final_recommendations.md) | 5.2 KB | Priority action list: H-class evidence gap (now resolved), image acquisition priority, special test sets, bias investigation, quality gate checklist (25 items, 17 complete). Architecture reminder. | ✅ Complete (H-class gap now resolved in expansion doc) |

---

### 3.5 `training/` — ML Pipeline (✅ CODE COMPLETE — NOT YET EXECUTED)

| File | Size | What It Contains | Status |
|------|------|-----------------|--------|
| [`requirements.txt`](training/requirements.txt) | 0.2 KB | All Python dependencies: torch, torchvision, pillow, pyyaml, numpy, pandas, matplotlib, opencv-python, imagehash, requests, tqdm, scikit-learn, jupyter | ✅ Ready to install |
| [`config.yaml`](training/config.yaml) | 7.7 KB | Full training configuration: dataset paths, class definitions, model parameters (MobileNetV2, ImageNet pretrained, 4 classes, dropout 0.3), Stage 1 (15 epochs, LR=0.001, frozen backbone), Stage 2 (30 epochs, LR=0.0001, unfreeze from features.14), augmentation, calibration, explainability, checkpointing, ONNX/TorchScript export paths. | ✅ Ready to use |
| [`train_mobilenetv2.py`](training/train_mobilenetv2.py) | 27.3 KB | Complete training script. Contains: `SWaMSMobileNetV2` class (MobileNetV2 + custom head), `get_transforms()` (train/val/test transforms), `get_dataloaders()`, `train_epoch()`, `evaluate()` (loss/accuracy/balanced_acc/per-class/confusion matrix), `train_stage()` (early stopping + checkpointing), `predict_single_image()` (with confidence threshold), main training orchestration, ONNX/TorchScript export. | ✅ Code complete — NOT YET RUN |
| [`evaluate.py`](training/evaluate.py) | 18.0 KB | Complete evaluation script. Contains: `GradCAM` class (PyTorch implementation of Selvaraju et al. 2017), `TemperatureScaling` class (post-hoc calibration), `expected_calibration_error()`, `evaluate_with_probs()`, `plot_confusion_matrix()`, `plot_confidence_distribution()`, bias analysis checklist. | ✅ Code complete — NOT YET RUN |
| [`data_pipeline.py`](training/data_pipeline.py) | 24.8 KB | Complete 25-step data cleaning pipeline. Implements: integrity check (PIL verify), quality filtering (Laplacian blur, brightness, resolution), SHA-256 exact deduplication, pHash near-duplicate detection (Hamming ≤ 8), leakage-safe group-level split, final audit (class balance, species dominance, source dominance, synthetic check), MobileNetV2 directory export. | ✅ Code complete — NOT YET RUN |
| [`mobilenetv2_pipeline.ipynb`](training/mobilenetv2_pipeline.ipynb) | 36.2 KB | Jupyter notebook with 13 sections: (0) Environment setup, (1) Dataset verification, (2) Transforms + DataLoaders, (3) Model architecture, (4) Stage 1 training, (5) Stage 2 fine-tuning, (6) Training history visualization, (7) Evaluation, (8) Calibration + reliability diagram, (9) Grad-CAM, (10) Bias analysis, (11) Single-image prediction, (12) Model export, (13) Final summary + deployment checklist. | ✅ Code complete — NOT YET RUN |

---

## 4. IMPLEMENTATION PROGRESS

### Phase 1: Research & Evidence Layer ✅ 100% COMPLETE

```
[✅] India-first classification framework defined (india_water_use_framework.md)
[✅] 52 taxa researched and classified
[✅] Water-use evidence matrix documented (water_use_evidence.csv)
[✅] All labels traced to CPWD / GRIHA / ICAR / BSI sources
[✅] WUCOLS cross-check completed (75% agree; 21% India-only)
[✅] POWO taxonomy verification for all 35 initial taxa
[✅] 8 synonym resolutions documented (taxonomy_audit.md)
[✅] H-class gap resolved (from 2 → 8 HIGH_CONFIDENCE H taxa)
[✅] All image sources evaluated and licensed status documented
[✅] References fully documented (7 categories)
```

### Phase 2: Metadata Infrastructure ✅ 100% SCHEMAS COMPLETE

```
[✅] species_catalog.csv — 35 taxa fully populated
[✅] water_use_evidence.csv — key evidence records populated
[✅] source_catalog.csv — all 15 sources evaluated
[✅] image_manifest.csv — schema defined; awaiting data
[✅] license_manifest.csv — schema defined; awaiting data
[✅] duplicate_groups.csv — schema defined; auto-populated by pipeline
[✅] excluded_images.csv — schema defined; auto-populated by pipeline
[✅] split_manifest.csv — schema defined; auto-populated by pipeline
[✅] class_balance_report.csv — schema defined; awaiting data
```

### Phase 3: Documentation & Reports ✅ 100% COMPLETE

```
[✅] dataset_card.md — full dataset card with all prompt-specified sections
[✅] quality_report.md — quality standards + pHash deduplication methodology
[✅] leakage_report.md — group-level split + 6 leakage types + special test sets
[✅] bias_report.md — 9 bias types + Grad-CAM checks + mitigation strategies
[✅] final_recommendations.md — priority actions + quality gate
[✅] README.md — complete project documentation
```

### Phase 4: ML Pipeline ✅ CODE 100% COMPLETE — ⏳ NOT YET EXECUTED

```
[✅] config.yaml — full training configuration
[✅] train_mobilenetv2.py — two-stage MobileNetV2 training
[✅] evaluate.py — evaluation + calibration + Grad-CAM
[✅] data_pipeline.py — 25-step data cleaning
[✅] mobilenetv2_pipeline.ipynb — Jupyter notebook
[✅] requirements.txt — dependencies
[⏳] Image acquisition NOT STARTED
[⏳] data_pipeline.py NOT YET RUN
[⏳] train_mobilenetv2.py NOT YET RUN
[⏳] evaluate.py NOT YET RUN
[⏳] Model training NOT COMPLETE
[⏳] Model calibration NOT COMPLETE
[⏳] Grad-CAM analysis NOT COMPLETE
```

---

## 5. WHAT REMAINS — LEFTOVER STEPS

### STEP A: Install Python Environment
**Status:** ⏳ NOT DONE  
**Command:**
```bash
cd C:\Users\rauna\Downloads\abhay\SWaMS_India_Plant_Water_Dataset\training
pip install -r requirements.txt
```
**Requirements:** Python 3.9+, CUDA GPU recommended (CPU will work but be slow)

---

### STEP B: Expand species_catalog.csv with 17 new taxa
**Status:** ⏳ NOT DONE  
**What:** The `species_research_expansion.md` file documents 17 new taxa (H-001 to H-008, VL-009 to VL-011, L-014 to L-015, M-011 to M-013) but these have NOT been added to `species_catalog.csv` yet.  
**Action:** Manually or programmatically add rows for: Nelumbo nucifera, Nymphaea spp., Musa spp., Heliconia psittacorum, Canna × generalis, Anthurium andraeanum, Impatiens balsamina, Chrysanthemum × morifolium, Calotropis procera, Capparis aphylla, Salvadora persica, Ziziphus mauritiana, Lantana camara, Pelargonium × hortorum, Cosmos sulphureus, Celosia argentea.

---

### STEP C: Image Acquisition
**Status:** ⏳ NOT DONE — This is the biggest remaining step  
**Instructions:** Read [`research/acquisition_guide.md`](research/acquisition_guide.md)  
**Sources to query (in priority order):**
1. **GBIF** — `https://api.gbif.org/v1/occurrence/search` — filter: country=IN, mediaType=StillImage, license=CC0/CC-BY
2. **iNaturalist** — `https://api.inaturalist.org/v1/observations` — filter: place_id=6681 (India), quality_grade=research, license=cc0/cc-by
3. **Wikimedia Commons** — for species with insufficient GBIF/iNat coverage
4. **Pl@ntNet** — only after verifying API bulk-use terms

**Targets:**

| Class | Taxa | Images/taxon | Class Total |
|-------|------|-------------|------------|
| VL | 11 | 150–200 | ~1,650–2,200 |
| L | 15 | 120–150 | ~1,800–2,250 |
| M | 16 | 120–150 | ~1,920–2,400 |
| H | 8 | 200–250 | ~1,600–2,000 |
| **Total** | **50** | | **~7,000–8,850** |

**During acquisition, populate:**
- `metadata/image_manifest.csv` — per-image: source, license, geographic data
- `metadata/license_manifest.csv` — license verification per image

---

### STEP D: Run Data Cleaning Pipeline
**Status:** ⏳ NOT DONE — Requires Step C first  
**Command:**
```bash
cd C:\Users\rauna\Downloads\abhay\SWaMS_India_Plant_Water_Dataset
python training/data_pipeline.py \
    --image_dir ./raw_images \
    --output_dir ./dataset \
    --manifest_out ./metadata/image_manifest.csv \
    --species_catalog ./metadata/species_catalog.csv
```
**What it does:**
- Steps 5–7: Integrity check, metadata extraction, taxonomy normalization
- Steps 12: Quality filter (blur, resolution, brightness)
- Step 13: SHA-256 exact duplicate removal
- Step 14: pHash near-duplicate detection (Hamming ≤ 8)
- Steps 16–18: Synthetic/multi-species/provenance filters
- Step 19: Group creation for leakage-safe split
- Steps 20–22: Leakage-safe train/val/test split
- Steps 23–24: Balance check + final audit
- Step 25: Export to `dataset/train/{VL,L,M,H}/`, `dataset/val/`, `dataset/test/`

**Populates automatically:**
- `metadata/duplicate_groups.csv`
- `metadata/excluded_images.csv`
- `metadata/split_manifest.csv`

---

### STEP E: Verify Dataset Balance
**Status:** ⏳ NOT DONE — Requires Step D first  
**Check:**
```python
import pandas as pd
manifest = pd.read_csv("metadata/image_manifest.csv")
print(manifest.groupby(["split", "class"]).size().unstack())
# Target: each class within ~10% of each other per split
```
**Fix if imbalanced:**
- Acquire more images for underrepresented classes
- Or enable `weighted_sampler: true` in `config.yaml` (use as last resort)

---

### STEP F: Train MobileNetV2 Model
**Status:** ⏳ NOT DONE — Requires Steps D + E first  
**Option 1 — Script:**
```bash
cd C:\Users\rauna\Downloads\abhay\SWaMS_India_Plant_Water_Dataset\training
python train_mobilenetv2.py --config config.yaml
```
**Option 2 — Jupyter Notebook:**
```bash
jupyter notebook mobilenetv2_pipeline.ipynb
# Run cells in order from Section 0 to Section 5
```
**Training configuration (from config.yaml):**
- Stage 1: 15 epochs, LR=0.001, backbone frozen, Adam optimizer
- Stage 2: 30 epochs, LR=0.0001, unfreeze MobileNetV2 from features.14
- Checkpoints saved to `training/checkpoints/`
- Best model selected by `val_balanced_accuracy`

**Expected duration:**
- CPU: ~2–4 hours for full pipeline
- GPU (e.g., RTX 3060): ~20–40 minutes

---

### STEP G: Run Evaluation
**Status:** ⏳ NOT DONE — Requires Step F first  
**Command:**
```bash
python evaluate.py \
    --config config.yaml \
    --checkpoint ./checkpoints/mobilenetv2_swams_stage2_best.pth
```
**What it produces:**
- `training/evaluation/test_metrics.json` — all metrics
- `training/evaluation/confusion_matrix.png`
- `training/evaluation/confidence_distribution.png`
- `training/evaluation/calibration_analysis.png`
- Temperature scaling calibration (optimal T parameter)

**Minimum acceptable performance:**
- Balanced Accuracy ≥ 0.75
- Per-class F1 ≥ 0.65 for all 4 classes
- ECE ≤ 0.10

---

### STEP H: Grad-CAM Review (Bias Check)
**Status:** ⏳ NOT DONE — Requires Step G first  
**Purpose:** Verify model attends to plant morphology, not background  
**Run:** Section 9 of `mobilenetv2_pipeline.ipynb`  
**Check:**  
- ✅ Heatmap highlights: leaves, canopy, stem, flowers  
- ❌ Heatmap must NOT highlight: background soil, pots, walls, watermarks  
- If >25% of images show background-dominant attention → retrain with more diverse images

---

### STEP I: Special Test Sets Evaluation
**Status:** ⏳ NOT DONE — Requires Step F first  
**1. Unseen Species Test:**
  - Hold out ≥ 3 species per class not in training
  - Run evaluation on this set only
  - Acceptable gap from standard test: < 20 percentage points
  
**2. Source-Held-Out Test:**
  - Train on GBIF + iNaturalist + Wikimedia
  - Test on held-out source (Kaggle or Pl@ntNet)
  - Acceptable gap: < 10 percentage points

---

### STEP J: Temperature Scaling Calibration
**Status:** ⏳ NOT DONE — Requires Step F first  
**Run:** Section 8 of `mobilenetv2_pipeline.ipynb`  
**What it does:** Finds optimal temperature T on validation set; apply to logits before softmax in production for better-calibrated confidence scores.

---

### STEP K: Export Models
**Status:** ⏳ NOT DONE — Requires Step F first  
**Auto-run** at end of `train_mobilenetv2.py` **OR** Section 12 of notebook:
- `training/mobilenetv2_swams_india.pt` — TorchScript (for PyTorch production)
- `training/mobilenetv2_swams_india.onnx` — ONNX (for cross-platform deployment)

---

### STEP L: Final Documentation Update
**Status:** ⏳ NOT DONE — After model evaluation  
Update the following with actual performance numbers:
- `reports/dataset_card.md` — add final image counts, split sizes
- `reports/bias_report.md` — fill in actual bias statistics table
- `reports/quality_report.md` — fill in actual quality statistics table
- `metadata/class_balance_report.csv` — fill in actual distribution

---

## 6. DEPENDENCY CHAIN — ORDER OF EXECUTION

```
A (Install deps)
    ↓
B (Expand species_catalog.csv)
    ↓
C (Image Acquisition)  ← THE MAIN BLOCKER
    ↓
D (data_pipeline.py)
    ↓
E (Verify balance)
    ↓
F (train_mobilenetv2.py)  ← CORE ML STEP
    ↓
    ├── G (evaluate.py)
    │       ↓
    │   H (Grad-CAM review)
    │       ↓
    │   I (Special test sets)
    │
    ├── J (Temperature calibration)
    │
    └── K (Model export)
            ↓
        L (Final docs update)
```

---

## 7. FILES THAT ARE FULLY READY TO USE RIGHT NOW

These files need no further work and can be used immediately:

| File | Ready For |
|------|----------|
| `research/india_water_use_framework.md` | Classification decisions; team review |
| `research/species_research.md` | Evidence review; peer review |
| `research/species_research_expansion.md` | H-class evidence review |
| `research/wucols_crosscheck.md` | WUCOLS disclaimer compliance check |
| `research/taxonomy_audit.md` | Taxonomy verification |
| `research/references.md` | Citations in any paper/report |
| `research/acquisition_guide.md` | Start image acquisition immediately |
| `metadata/species_catalog.csv` | 35 taxa reference data |
| `metadata/source_catalog.csv` | Source decisions reference |
| `metadata/water_use_evidence.csv` | Evidence audit |
| `reports/dataset_card.md` | Dataset documentation |
| `training/requirements.txt` | `pip install -r requirements.txt` |
| `training/config.yaml` | Edit if needed, then run training |

---

## 8. FILES THAT NEED DATA POPULATED (Empty CSVs)

These files have correct schemas but no image data yet. They will be populated during and after image acquisition:

| File | Populated By | When |
|------|-------------|------|
| `metadata/image_manifest.csv` | Manual + acquisition scripts | During STEP C |
| `metadata/license_manifest.csv` | Manual license verification | During STEP C |
| `metadata/duplicate_groups.csv` | `data_pipeline.py` auto | During STEP D |
| `metadata/excluded_images.csv` | `data_pipeline.py` auto | During STEP D |
| `metadata/split_manifest.csv` | `data_pipeline.py` auto | During STEP D |
| `metadata/class_balance_report.csv` | Manual/script | After STEP D |

---

## 9. QUALITY GATE — CURRENT STATUS

```
Research Phase:
[✅] Indian-focused framework documented
[✅] Taxonomy verified (POWO alignment, synonyms resolved)
[✅] Water-use evidence documented
[✅] VL/L/M/H labels traceable
[✅] No invented labels
[✅] 52 approved taxa (11 VL / 15 L / 16 M / 8 H)
[✅] Multiple independent image sources identified and evaluated
[✅] License status framework defined
[✅] Duplicate removal methodology documented
[✅] Leakage prevention methodology documented
[✅] Source bias methodology documented
[✅] Disease bias methodology documented (PlantVillage excluded)
[✅] Synthetic images policy documented (excluded from core)
[✅] MobileNetV2 directory structure created
[✅] Metadata CSV schemas created
[✅] Dataset card created
[✅] WUCOLS cross-check documented
[✅] FAO-56 integration documented
[✅] H-class gap resolved (8 HIGH_CONFIDENCE H taxa)

Image + Training Phase:
[⏳] Image acquisition (PENDING — STEP C)
[⏳] License verification per image (PENDING — STEP C)
[⏳] Duplicate removal executed (PENDING — STEP D)
[⏳] Class balance achieved (PENDING — STEP E)
[⏳] Taxon balance achieved (PENDING — STEP E)
[⏳] Train/val/test split executed (PENDING — STEP D)
[⏳] Bias investigation complete (PENDING — STEP H)
[⏳] Model training complete (PENDING — STEP F)
[⏳] Model calibration complete (PENDING — STEP J)
[⏳] Model export complete (PENDING — STEP K)
[⏳] Final documentation updated (PENDING — STEP L)
```

---

## 10. IMPORTANT WARNINGS AND CONSTRAINTS

> **Do NOT begin model training until the dataset is balanced.**  
> A dataset where H has 500 images and VL has 2,000 images will produce a severely biased model.

> **Do NOT use PlantVillage or similar disease-classification datasets.**  
> Disease symptoms create false correlations between foliage health and water class.

> **Do NOT label using visual appearance.**  
> Only labels from `water_label_audit.md` with APPROVED training status may be used.

> **Do NOT treat MobileNetV2 output as irrigation volume.**  
> VL/L/M/H is a qualitative prior. Always combine with IoT sensor data and FAO-56 ETo in the downstream SWaMS irrigation decision layer.

> **Do NOT skip the group-level split.**  
> If you split at image level instead of group level, near-duplicate images will appear in both train and test, making evaluation meaningless.

---

## 11. SUMMARY TABLE

| Phase | Status | Files |
|-------|--------|-------|
| Research (framework, species, sources) | ✅ Complete | 9 files in `research/` |
| Metadata schemas | ✅ Complete | 9 files in `metadata/` |
| Data populated (species_catalog, evidence, source_catalog) | ✅ Complete | 3 files |
| Data to be populated (image manifests) | ⏳ Pending acquisition | 6 files |
| Reports (dataset card, quality, leakage, bias) | ✅ Complete | 5 files in `reports/` |
| ML pipeline code | ✅ Complete | 6 files in `training/` |
| Image acquisition | ⏳ NOT STARTED | See Step C |
| Data cleaning pipeline execution | ⏳ NOT STARTED | See Step D |
| Model training | ⏳ NOT STARTED | See Step F |
| Model evaluation | ⏳ NOT STARTED | See Step G |
| Model export | ⏳ NOT STARTED | See Step K |

**Total files created: 31**  
**Research phase completion: 100%**  
**Execution phase completion: 0% (requires real images)**
