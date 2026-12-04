# SWaMS India Plant Water-Use Classification Framework
**Version:** 1.0  
**Date:** October 2026  
**Project:** Smart Water Management System (SWaMS) — India  
**Document type:** Research Framework

---

## 1. Purpose and Scope

This document defines the conceptual, methodological, and institutional framework for the **SWaMS India Plant Water-Need Classification System**. The system produces four qualitative water-need labels:

| Code | Name       | Interpretation                                      |
|------|------------|-----------------------------------------------------|
| VL   | Very Low   | Plant sustains on minimal supplemental irrigation once established; highly drought-adapted |
| L    | Low        | Plant needs occasional supplemental irrigation; drought-tolerant but benefits from periodic watering |
| M    | Moderate   | Plant requires regular irrigation; not drought-tolerant, but not a heavy consumer |
| H    | High       | Plant requires frequent and substantial irrigation; moisture-dependent |

These classes are **SWaMS research classes**. They are **not** an existing Indian national standard.  
They are qualitative proxies, analogous in concept to WUCOLS plant-factor classes, but derived from India-specific evidence.

---

## 2. Why WUCOLS Is NOT the Primary Framework

### 2.1 What WUCOLS Is

WUCOLS (Water Use Classification of Landscape Species) is a publication by the University of California Cooperative Extension and the California Department of Water Resources. The current edition is **WUCOLS V (2021)**. It assigns plant water-use ratings across six California climate regions:

| Region | Description            |
|--------|------------------------|
| R1     | North-Central Coastal  |
| R2     | Central Valley         |
| R3     | South Coastal          |
| R4     | High and Inland Desert |
| R5     | Intermediate Desert    |
| R6     | Tropical               |

WUCOLS uses **Plant Factor (PF)** derived from:

```
ETL = PF x ETo
```

where ETL = landscape evapotranspiration and ETo = reference ET.

### 2.2 Why WUCOLS Cannot Be the Indian Standard

1. **Geographic specificity:** WUCOLS ratings are assigned per California region. Not validated for Indian agro-climatic conditions, Indian soils, Indian monsoon patterns, or Indian landscape contexts.
2. **Climatic mismatch:** California's Mediterranean climate is fundamentally different from India's monsoon-dominated, highly variable climate spanning tropical, semi-arid, arid, sub-humid, humid, and alpine zones.
3. **Species overlap is partial:** Many Indian-native species absent from WUCOLS. Many WUCOLS species are Californian or Mediterranean natives not commonly used in Indian landscapes.
4. **No Indian institutional endorsement:** No Indian government body (CPWD, BIS, GRIHA, ICAR) has adopted or adapted WUCOLS for Indian use.
5. **No Indian evidence basis:** WUCOLS ratings are based on California expert consensus and California field data.

### 2.3 WUCOLS Role in SWaMS

WUCOLS is used only as:
- **Conceptual reference** for the VL/L/M/H framework structure
- **Terminology source** for the "Plant Factor" concept
- **Cross-check tool**: where an Indian species also has a WUCOLS rating, that rating is compared (not adopted) as a sanity check
- **Methodology inspiration**: expert-consensus qualitative classification approach adapted for the Indian context

> **Declaration:** SWaMS India does NOT claim WUCOLS as its labeling authority. All SWaMS labels are derived from India-focused evidence.

---

## 3. India-First Evidence Hierarchy

### Tier 1 — Indian Official and Institutional Sources

#### 3.1 Central Public Works Department (CPWD)

**Authority:** Ministry of Housing and Urban Affairs, Government of India  
**Relevance:** CPWD is responsible for government buildings, campus landscaping, and public infrastructure across India.

CPWD documents relevant to this framework:
- Horticulture Guidelines — specify native/low-water species for different Indian climate zones
- Green Building and Landscaping Guidelines — promote drought-tolerant native species
- Planting specifications for hot-dry zones — explicitly list hardy, low-water landscape species

CPWD guidance is particularly strong for:
- Hot-dry climate zones (Rajasthan, Gujarat, Delhi NCR)
- Roadside and campus landscaping
- Government institutional landscapes
- Native and drought-tolerant species lists

**Use in SWaMS:** CPWD species descriptions of "drought tolerant," "hardy," "low maintenance," and "low water" are used as Tier 1 qualitative evidence for VL and L classification.

#### 3.2 GRIHA (Green Rating for Integrated Habitat Assessment)

**Authority:** GRIHA Council (promoted by TERI and Ministry of New and Renewable Energy, GoI)

Relevant GRIHA publications:
- *Native Vegetation Species for Each Agro-Climatic Zone in India* — maps native species to India's 15 agro-climatic zones
- GRIHA landscape criteria specify water-efficient and native planting
- GRIHA Landscape Sustainability credits promote rainwater-independent planting for established landscapes

**Use in SWaMS:** 
- GRIHA's agro-climatic zone mapping adopted as primary Indian agro-climatic stratification reference
- GRIHA native-species lists provide strong evidence for climate adaptation and low supplemental irrigation needs

#### 3.3 ICAR Ecosystem

**Authority:** Indian Council of Agricultural Research (Government of India)

Institutes consulted:
- ICAR-IARI (Indian Agricultural Research Institute, New Delhi)
- ICAR-IIHR (Indian Institute of Horticultural Research, Bengaluru)
- ICAR-CAZRI (Central Arid Zone Research Institute, Jodhpur)
- ICAR-NBPGR (National Bureau of Plant Genetic Resources)
- ICAR-NRCAF (National Research Centre for Agroforestry)
- State Agricultural Universities (PAU Ludhiana, TNAU Coimbatore, UAS Bengaluru, GBPUA&T Pantnagar)

ICAR sources provide:
- Measured irrigation requirements (experimental data)
- Crop/plant coefficients (Kc values) where published
- Drought tolerance studies
- Evapotranspiration experiments
- Water-use efficiency data

**Critical rule:** An ICAR source is used only when it contains water-use relevant evidence — not merely because it mentions a species.

#### 3.4 Botanical Survey of India (BSI)

**Authority:** Ministry of Environment, Forest and Climate Change, GoI

Used for:
- Confirming native/endemic status
- Providing accurate botanical names and synonyms
- Verifying Indian distribution and natural range

**NOT used for water-use classification** (BSI data is floristic, not agronomic).

---

### Tier 2 — Peer-Reviewed Scientific Literature

Peer-reviewed publications for:
- ETc and Kc measurements for Indian conditions
- Drought physiology and water stress studies
- Landscape water-use experiments
- Irrigation trials

Key journals consulted:
- Agricultural Water Management
- Irrigation Science
- Journal of the Indian Society of Soil Science
- Indian Journal of Horticulture
- Indian Journal of Agricultural Sciences
- Scientia Horticulturae
- Plant and Soil

**Geographic limitation rule:** Studies conducted in non-Indian climates are noted and are not directly applied as Indian ground truth.

---

### Tier 3 — FAO Publications

**FAO-56** (Allen et al., 1998) is the core scientific reference for the irrigation calculation layer:

```
ETc = Kc x ETo
```

**Critical architectural principle:**

> MobileNetV2 does NOT calculate ETo.
> MobileNetV2 does NOT calculate ETc.
> MobileNetV2 does NOT output litres/day.
> MobileNetV2 outputs: VL / L / M / H + confidence

---

## 4. SWaMS Agro-Climatic Stratification

India uses the **Planning Commission of India's 15 Agro-Climatic Zones** (also referenced by GRIHA):

| Zone | Name                              | Representative States              |
|------|-----------------------------------|------------------------------------|
| I    | Western Himalayan                 | J&K, Himachal Pradesh, Uttarakhand |
| II   | Eastern Himalayan                 | Sikkim, Assam hills, NE states     |
| III  | Lower Gangetic Plains             | West Bengal, Bihar (E)             |
| IV   | Middle Gangetic Plains            | UP (E), Bihar (W)                  |
| V    | Upper Gangetic Plains             | UP (W), Uttarakhand plains         |
| VI   | Trans-Gangetic Plains             | Punjab, Haryana, Rajasthan (N)     |
| VII  | Eastern Plateau and Hills         | Jharkhand, Odisha, Chhattisgarh    |
| VIII | Central Plateau and Hills         | MP, Rajasthan (SE), UP (S)         |
| IX   | Western Plateau and Hills         | Maharashtra, Karnataka (N)         |
| X    | Southern Plateau and Hills        | AP, Karnataka, Tamil Nadu (N)      |
| XI   | East Coast Plains and Hills       | Tamil Nadu, AP coast               |
| XII  | West Coast Plains and Ghats       | Kerala, Goa, Karnataka coast       |
| XIII | Gujarat Plains and Hills          | Gujarat                            |
| XIV  | Western Dry Region                | Rajasthan (Thar Desert)            |
| XV   | The Islands                       | Andaman, Nicobar, Lakshadweep      |

**Important:** The same species may have different supplemental irrigation needs across climate zones. SWaMS records zone-specific evidence and avoids universal claims when regional data differs.

---

## 5. VL/L/M/H Classification Methodology

### 5.1 Class Definition Reference

| Class | Supplemental Irrigation (established landscape) | Approximate PF analogy | Drought Tolerance |
|-------|--------------------------------------------------|------------------------|-------------------|
| VL    | Minimal or none once established; survives on rainfall in adapted zones | 0.00-0.10 | Very high |
| L     | Occasional supplemental; may need seasonal watering in dry months | 0.10-0.30 | High |
| M     | Regular irrigation required; cannot sustain without supplemental water | 0.40-0.60 | Moderate |
| H     | Frequent, substantial irrigation; moisture-dependent | >0.60 | Low |

**Note:** PF analogies are conceptual only. SWaMS does not publish Kc values without verified quantitative evidence.

### 5.2 Label Derivation Rules

| Rule | Description |
|------|-------------|
| R1   | Never label from visual appearance |
| R2   | Never label from nursery descriptions alone |
| R3   | Never label from AI/blog/social-media sources |
| R4   | Never label from Kaggle or Roboflow labels |
| R5   | Never treat drought tolerance as equivalent to water requirement |
| R6   | Never create universal class for species with regional evidence only |
| R7   | Require corroboration for qualitative-only evidence |
| R8   | Record all contradictory evidence; explain discrepancy |
| R9   | Exclude UNRESOLVED species from core training set |
| R10  | Climate zone of origin ≠ irrigation requirement in landscape |

### 5.3 Confidence Assignment

| Confidence Level  | Criteria |
|-------------------|----------|
| HIGH_CONFIDENCE   | 2+ independent Indian sources + quantitative evidence OR 3+ high-quality institutional/peer-reviewed sources |
| MEDIUM_CONFIDENCE | 1-2 Indian sources with qualitative evidence + supporting climate logic |
| LOW_CONFIDENCE    | Single qualitative source or conflicting evidence |
| UNRESOLVED        | Insufficient evidence; excluded from core training |

---

## 6. SWaMS System Architecture

```
                    PLANT IMAGE
                         |
                         v
                   MobileNetV2
              (224x224, ImageNet pretrained)
                         |
                         v
              VL / L / M / H + confidence
                         |
                         v
             Plant Water-Use Prior (SWaMS class)
                         |
         +---------------+-----------------+
         |                                 |
         v                                 v
IoT / Weather Sensor Data           Site Context Data
  - Soil moisture                     - Plant density
  - Temperature (C)                   - Canopy cover
  - Humidity (%)                      - Soil texture/type
  - Rainfall (mm)                     - Microclimate
  - Solar radiation (W/m2)            - Growth stage
  - Wind speed (m/s)                  - Planting zone
  - Computed ETo (Penman-Monteith)
                         |
                         v
            Irrigation Decision Layer
            (FAO-56 ETc = Kc x ETo basis)
                         |
                         v
           Irrigation Amount / Duration
```

**Module separation:**
- **Module 1 (AI Classifier):** MobileNetV2 -> VL/L/M/H
- **Module 2 (Agronomic Calculator):** FAO-56 ET -> litres/duration

---

## 7. india_status Field

| Value               | Definition |
|---------------------|------------|
| NATIVE              | Indigenous to India |
| ENDEMIC             | Found only in India |
| NATURALIZED         | Non-native but established in Indian wild/semi-wild |
| INTRODUCED          | Non-native, cultivated but not naturalized |
| COMMONLY_CULTIVATED | Widely grown in Indian gardens regardless of origin |
| ORNAMENTAL_INTRODUCED | Introduced primarily for ornamental use |
| UNKNOWN             | Origin unclear |

---

## 8. Scientific Limitation Statement

> A plant photograph does not directly measure plant water requirement.
> The MobileNetV2 classifier learns a visual proxy associated with plant morphology and taxon identity.
> This proxy is correlated with, but not equal to, actual water consumption.

Therefore:
- VL/L/M/H does NOT equal litres/day
- Plant image does NOT equal actual water requirement
- The classifier output is a qualitative prior, not an agronomic command

---

## 9. References

| # | Document | Organization | Year | URL |
|---|----------|-------------|------|-----|
| 1 | WUCOLS V: Water Use Classification of Landscape Species | UC Cooperative Extension / CDFA | 2021 | https://ucanr.edu/sites/WUCOLS/ |
| 2 | Crop Evapotranspiration (FAO-56) | FAO / Allen et al. | 1998 | https://www.fao.org/3/X0490E/x0490e00.htm |
| 3 | Native Vegetation Species for Each Agro-Climatic Zone in India | GRIHA Council | Current | https://www.grihaindia.org |
| 4 | CPWD Horticulture Guidelines | CPWD, GoI | Various | https://cpwd.gov.in |
| 5 | Agro-Climatic Zone Delineation | Planning Commission / ICAR | 1989+ | https://icar.org.in |
| 6 | Flora of India (BSI) | Botanical Survey of India | Ongoing | https://bsi.gov.in |
| 7 | Plants of the World Online (POWO) | Kew Gardens | 2024 | https://powo.science.kew.org |
| 8 | World Flora Online | WFO Consortium | 2024 | https://worldfloraonline.org |
| 9 | GBIF | GBIF Secretariat | 2024 | https://www.gbif.org |
| 10 | iNaturalist | iNaturalist / Cal. Academy of Sciences | 2024 | https://www.inaturalist.org |
