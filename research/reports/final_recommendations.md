# SWaMS India — Final Recommendations
**Version:** 1.0  
**Date:** October 2026

---

## Status: Research Phase Complete — Image Acquisition Phase Required

The evidence research phase is complete. The following critical actions must be completed before model training.

---

## Priority 1: H-Class Evidence Gap (CRITICAL)

The High water-need class currently has only **2 HIGH_CONFIDENCE** approved taxa (Rosa hybrida, Dahlia summer). This is insufficient for 1,500–2,000 target images with good taxon diversity.

**Immediate action:** Collect evidence for the following H-candidate taxa:

| Candidate | Evidence Needed |
|---|---|
| Musa spp. (Banana) | ICAR-NRC Banana irrigation data; available |
| Nelumbo nucifera (Lotus) | Aquatic; inherently H; BSI + GRIHA native |
| Nymphaea spp. (Water lily) | Aquatic; H expected; confirm with sources |
| Heliconia spp. | Tropical; H expected; ICAR-IIHR data |
| Canna hybrida | Upgrade from LOW to MEDIUM/HIGH confidence |
| Impatiens balsamina | Research Indian floriculture data |
| Chrysanthemum (productive) | ICAR-IARI data available for cut-flower |

**Target:** 20+ HIGH/MEDIUM confidence H taxa before image acquisition.

---

## Priority 2: Image Acquisition

Execute the 25-step data cleaning pipeline defined in the project specification:

```
1.  Source discovery          → already complete (source_catalog.csv)
2.  Source verification       → already complete
3.  License verification      → verify per-image (GBIF/iNaturalist/Wikimedia)
4.  Image acquisition         → GBIF + iNaturalist API queries
5.  Image integrity check     → PIL/OpenCV integrity scan
6.  Metadata extraction       → from GBIF/iNaturalist API responses
7.  Taxonomy normalization    → map to accepted POWO names
8.  WUCOLS cross-check        → already documented (wucols_crosscheck.md)
9.  Indian evidence collection → complete for 35 taxa; expand to 100+
10. Water-use evidence scoring → complete for current taxa
11. Final SWaMS label assignment → complete for HIGH/MEDIUM confidence taxa
12. Image quality filtering   → blur_score, brightness, resolution checks
13. Exact duplicate removal   → SHA-256 comparison
14. Near-duplicate removal    → pHash/dHash comparison
15. Cross-source deduplication → pHash cross-platform check
16. Disease/source-bias filter → exclude PlantVillage; flag diseased images
17. Multi-species filtering   → flag images with dominant multiple species
18. Provenance filtering      → exclude unverified rights images
19. Group creation            → group by observation/session/photographer
20. Leakage-safe split        → split at GROUP level (70/15/15)
21. Class balancing           → check VL=L=M=H ± 10%
22. Taxon balancing           → no species >10% of a class
23. Source balancing          → no source >40% of any class
24. Final audit               → all quality gates below
25. MobileNetV2 export        → directory structure per config.yaml
```

---

## Priority 3: Special Test Sets

Create before training:

1. **Unseen Species Test:** Hold out ≥3 species per class not in training
2. **Source-Held-Out Test:** Hold out one entire source (e.g., Wikimedia) from training; evaluate on it to detect source-style bias

---

## Priority 4: Bias Investigation Before Deployment

After initial model training, investigate all biases listed in `metadata/image_manifest.csv` and `reports/bias_report.md`:

- Species memorization (Grad-CAM + unseen species test)
- Geographic background correlation
- Source/camera style correlation
- Disease correlation
- Season/deciduous confusion

---

## Quality Gate Checklist

```
[✓] Indian-focused framework documented
[✓] Taxonomy verified (POWO alignment)
[✓] Water-use evidence documented (water_use_evidence.csv)
[✓] VL/L/M/H labels traceable (water_label_audit.md)
[✓] No invented labels
[✓] Multiple independent image sources identified
[✓] License status framework defined
[✓] Duplicate removal methodology documented
[✓] Train/test leakage methodology documented
[✓] Source bias methodology documented
[✓] Disease bias methodology documented (PlantVillage excluded)
[✓] Synthetic images policy documented (excluded from core)
[✓] MobileNetV2 directory structure created
[✓] Metadata CSV schemas created
[✓] Dataset card created
[✓] WUCOLS cross-check documented
[✓] FAO-56 integration documented
[ ] Image acquisition complete (PENDING)
[ ] License verification per image (PENDING)
[ ] Duplicate removal executed (PENDING)
[ ] Class balance achieved (PENDING — H class needs evidence expansion)
[ ] Taxon balance achieved (PENDING)
[ ] Train/val/test split executed (PENDING)
[ ] Bias investigation complete (PENDING — requires trained model)
[ ] Model training complete (PENDING)
[ ] Model calibration complete (PENDING)
```

---

## Architecture Reminder

```
Plant Image → MobileNetV2 → VL/L/M/H + confidence
                    ↓ (qualitative prior only)
                    + IoT sensor data + FAO-56 ETo
                    ↓
            SWaMS Irrigation Decision Layer
                    ↓
         Irrigation amount / duration
```

MobileNetV2 output = qualitative class prior.  
It is NOT a direct irrigation command.  
It is NOT litres/day.  
It is NOT ETo or ETc.
