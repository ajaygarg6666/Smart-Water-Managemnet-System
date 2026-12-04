# SWaMS India — Source Research Document
**Version:** 1.0  
**Date:** October 2026  
**Purpose:** Catalog all image and data sources evaluated for the SWaMS India dataset

---

## 1. Overview

This document catalogs every data source evaluated for the SWaMS India Plant Water-Need Dataset. For each source the following is documented:
- Purpose in the project
- Authority level
- Data available
- License status
- Limitations
- Decision: used/not used
- URL

---

## 2. Image Sources

### 2.1 GBIF — Global Biodiversity Information Facility

| Field | Value |
|---|---|
| Source Type | Occurrence and image repository |
| URL | https://www.gbif.org |
| Provider | GBIF Secretariat (international) |
| Country Focus | Global (including India) |
| Authority Level | HIGH — internationally recognized biodiversity infrastructure |
| Data Available | Occurrence records, taxonomy, associated media (images), geographic metadata |
| Taxonomy Quality | HIGH — backbone taxonomy with Kew/WCVP alignment |
| Image Quality | VARIABLE — community submitted; ranges from museum specimens to field photos |
| License Notes | GBIF occurrence data is licensed CC BY 4.0 or CC0. HOWEVER, GBIF explicitly warns that associated media (images) may have more restrictive individual licenses. Each image license MUST be verified individually at the record level. |
| License Status | VERIFY PER IMAGE — do not assume all GBIF images are freely reusable |
| Provenance Quality | HIGH — records include collector, institution, location, date |
| Duplicate Risk | MEDIUM — same specimen/observation may appear multiple times |
| Used for Dataset | YES — primary source for occurrence-linked field photographs |
| Reason for Inclusion | Best available structured biodiversity image data with taxonomy metadata; strong Indian coverage |
| Limitations | Image licenses variable; some images are herbarium specimens; quality varies widely |
| Retrieval Date | October 2026 |

**GBIF Image Acquisition Strategy:**
- Query using accepted botanical names (POWO-aligned)
- Filter: country = India (country code IN)
- Filter: basis of record = HUMAN_OBSERVATION or LIVING_SPECIMEN
- Filter: media type = StillImage
- Filter: license = CC0, CC_BY, CC_BY_NC (then verify individually)
- Exclude: herbarium specimens unless relevant
- Record: gbifID, occurrenceID, species, decimalLatitude, decimalLongitude, stateProvince, license, rightsHolder, mediaURL for each retained image

---

### 2.2 iNaturalist

| Field | Value |
|---|---|
| Source Type | Citizen-science observation platform with photos |
| URL | https://www.inaturalist.org |
| Provider | iNaturalist / California Academy of Sciences |
| Country Focus | Global (strong India coverage via India Nature Watch) |
| Authority Level | HIGH for observation data; MEDIUM for taxonomy (community-verified but not institutional) |
| Data Available | Observations with field photographs; GPS coordinates; date; taxon information; quality grades |
| Taxonomy Quality | HIGH — iNaturalist taxonomy follows ITIS/Kew; "Research Grade" observations are community-verified |
| Image Quality | HIGH — real field photographs from smartphones and cameras |
| License Notes | iNaturalist users retain IP rights over their images. Individual images carry distinct licenses. Many are CC BY-NC (non-commercial) or CC BY. Some are All Rights Reserved. MUST verify per image before use. |
| License Status | VERIFY PER OBSERVATION — iNaturalist observations API returns license per observation |
| Provenance Quality | HIGH — observer, date, location, quality grade all recorded |
| Duplicate Risk | LOW within iNaturalist; MEDIUM cross-source (same photo may appear on GBIF, Wikimedia) |
| Used for Dataset | YES — primary source for high-quality Indian field photographs |
| Reason for Inclusion | Best real-world field photo quality; strong Indian photographer community; geographic diversity |
| Limitations | Non-commercial license on many images limits some redistribution; quality-grade filter essential |
| Retrieval Date | October 2026 |

**iNaturalist Image Acquisition Strategy:**
- Use iNaturalist API: https://api.inaturalist.org/v1/observations
- Filter: place_id = India (place_id 6681)
- Filter: quality_grade = research
- Filter: taxon_name = [accepted botanical name]
- Filter: license = cc-by, cc-by-sa, cc-by-nc (check each)
- Record: id, uuid, taxon, place_guess, latitude, longitude, observed_on, license_code, user, photos[url], photos[license_code]
- Exclude: captive/cultivated observations unless species-specific documentation needed

---

### 2.3 Wikimedia Commons

| Field | Value |
|---|---|
| Source Type | Open media repository |
| URL | https://commons.wikimedia.org |
| Provider | Wikimedia Foundation |
| Authority Level | MEDIUM — community-managed; variable quality |
| Data Available | Free-use images of plants; variable geographic and contextual metadata |
| Taxonomy Quality | MEDIUM — file names and categories may use outdated or synonymous names |
| Image Quality | HIGH to MEDIUM — professional botanical photos and common garden photos |
| License Notes | Files under CC BY, CC BY-SA, CC0, and public domain are freely reusable. Each file has an individual license; must check the specific file license page. |
| License Status | VERIFY PER FILE — check file description page for specific license |
| Provenance Quality | MEDIUM — author often recorded; location and date variable |
| Duplicate Risk | MEDIUM — same images may appear on GBIF/iNaturalist |
| Used for Dataset | YES — supplementary source for additional species coverage |
| Reason for Inclusion | Good coverage of cultivated ornamental and landscape species; many high-quality botanical photographs |
| Limitations | Limited Indian-specific field context; some images are cultivated specimens in botanical gardens |
| Retrieval Date | October 2026 |

---

### 2.4 Pl@ntNet

| Field | Value |
|---|---|
| Source Type | AI-assisted plant identification app with image database |
| URL | https://plantnet.org / https://identify.plantnet.org |
| Provider | INRAE, CIRAD, INRIA, IRD, Tela Botanica |
| Authority Level | MEDIUM — community observations; taxonomy linked to Kew/POWO |
| Data Available | Plant photographs with taxon identification; geographic data |
| Taxonomy Quality | HIGH — linked to POWO backbone |
| Image Quality | HIGH — app-optimized field photos |
| License Notes | Pl@ntNet images submitted under CC BY-SA 2.0 by default. API terms of service and individual project terms must be verified before bulk use. |
| License Status | VERIFY API TERMS + individual license before bulk acquisition |
| Duplicate Risk | MEDIUM — many Pl@ntNet images also appear on GBIF/iNaturalist (Pl@ntNet data published to GBIF) |
| Used for Dataset | CONDITIONALLY — after license/API verification |
| Reason for Inclusion | Good quality field photos; strong tropical plant coverage |
| Limitations | India coverage less extensive than iNaturalist; potential overlap with GBIF records |
| Retrieval Date | October 2026 |

---

### 2.5 Kaggle

| Field | Value |
|---|---|
| Source Type | Data science/ML competition platform with community datasets |
| URL | https://www.kaggle.com/datasets |
| Authority Level | LOW as botanical authority; HIGH as image source (when provenance verified) |
| Data Available | Numerous plant image datasets (disease, species identification, etc.) |
| Taxonomy Quality | VARIABLE — dataset-specific; many use common names or rough categories |
| Image Quality | VARIABLE — dataset-specific |
| License Notes | Kaggle supports multiple dataset licenses. The license is metadata at the DATASET level. Common licenses: CC0, CC BY, DbCL, Other. Must check the specific dataset page for its license. "Kaggle = free" is NOT a valid assumption. |
| License Status | VERIFY PER DATASET before use |
| Provenance Quality | LOW to MEDIUM — most datasets do not track original image provenance |
| Duplicate Risk | HIGH — same images often appear across multiple Kaggle datasets |
| Used for Dataset | CONDITIONALLY — only after: license verified + labels inspected + provenance checked |
| Reason for Inclusion | May supplement image count for underrepresented species |
| Reason for Exclusion (conditional) | Labels often invalid for SWaMS classification; provenance often unverifiable; disease dataset contamination risk |
| Limitations | Labels cannot be used as water-use ground truth; provenance rarely traceable; high duplicate risk |
| Retrieval Date | October 2026 |

**Kaggle datasets evaluated:**

| Dataset | Version | License | Water-Use Relevant? | Decision |
|---|---|---|---|---|
| PlantVillage Dataset | Various | CC0 (original research) | NO — disease classification | EXCLUDED — disease correlation risk |
| Plant Seedlings Dataset (Aarhus) | Various | CC BY 4.0 | NO — species ID; non-Indian | EXCLUDED — non-Indian, seedling context |
| Flowers Recognition | Various | CC0 | PARTIAL — some Indian species | CONDITIONALLY INCLUDED after taxonomy verification |
| Indian Medicinal Plants | Dataset-specific | CHECK | NO direct water use | EXCLUDED as water-use source; CONDITIONALLY as image source after taxonomy verification |

---

### 2.6 Roboflow Universe

| Field | Value |
|---|---|
| Source Type | ML dataset platform with computer vision datasets |
| URL | https://universe.roboflow.com |
| Authority Level | LOW as botanical authority; VARIABLE as image source |
| Data Available | Large collection of annotated plant image datasets |
| Taxonomy Quality | LOW — project-level; often commercial/informal naming |
| Image Quality | VARIABLE |
| License Notes | Roboflow Universe hosts datasets with varying licenses — CC BY 4.0, MIT, Apache 2.0, CC0, and others. License is documented at the project level on the dataset card. Must check specific project. "Roboflow = free" is NOT a valid assumption. |
| License Status | VERIFY PER PROJECT before use |
| Provenance Quality | LOW — original image source rarely documented |
| Duplicate Risk | HIGH — images from GBIF, iNaturalist, Wikimedia often re-uploaded to Roboflow |
| Used for Dataset | CONDITIONALLY — only specific, verified, provenance-clear projects |
| Reason for Exclusion (conditional) | Roboflow labels are NOT valid water-use ground truth; high cross-source duplication; poor provenance |
| Limitations | Labels entirely invalid for SWaMS classification purpose |
| Retrieval Date | October 2026 |

---

## 3. Botanical and Taxonomic Sources

### 3.1 Plants of the World Online (POWO) — Kew Gardens

| Field | Value |
|---|---|
| Source Type | Taxonomic database |
| URL | https://powo.science.kew.org |
| Provider | Royal Botanic Gardens, Kew |
| Authority Level | HIGHEST — internationally recognized plant taxonomy authority |
| Data Available | Accepted botanical names, synonyms, family, distribution, references |
| License | Database: CC BY 4.0. Must check media individually. |
| Used for Dataset | YES — primary taxonomy authority |
| Purpose | Normalize all taxon names; verify accepted names; record synonyms |

### 3.2 World Flora Online (WFO)

| Field | Value |
|---|---|
| Source Type | Taxonomic database |
| URL | https://worldfloraonline.org |
| Provider | WFO Consortium |
| Authority Level | HIGH — global collaborative taxonomy |
| Used for Dataset | YES — secondary taxonomy cross-check |
| Purpose | Cross-check POWO determinations |

### 3.3 Botanical Survey of India (BSI)

| Field | Value |
|---|---|
| Source Type | National flora database |
| URL | https://bsi.gov.in |
| Provider | BSI, Ministry of Environment, Forest and Climate Change, GoI |
| Authority Level | HIGH for Indian native status |
| Used for Dataset | YES — verify india_status (NATIVE/ENDEMIC/etc.) |
| Purpose | Confirm native Indian range; verify botanical identity in Indian context |

---

## 4. Water-Use Evidence Sources

### 4.1 CPWD (Central Public Works Department)

| Field | Value |
|---|---|
| Source Type | Indian government institutional guidelines |
| URL | https://cpwd.gov.in |
| Provider | Ministry of Housing and Urban Affairs, GoI |
| Authority Level | TIER 1 — highest for Indian government landscape guidance |
| Water-Use Value | HIGH — explicitly lists drought-tolerant, low-water species for Indian zones |
| Used as | Primary Tier 1 evidence for VL and L classification |
| Limitations | Qualitative only; no Kc or numeric ET data typically provided |

### 4.2 GRIHA Council

| Field | Value |
|---|---|
| Source Type | Indian green building council publications |
| URL | https://www.grihaindia.org |
| Provider | GRIHA Council (TERI + MoNRE, GoI) |
| Authority Level | TIER 1 — national green building rating body |
| Water-Use Value | HIGH — native vegetation publication with agro-climatic zone mapping |
| Used as | Primary Tier 1 evidence; agro-climatic zone stratification framework |

### 4.3 ICAR and Institutes

| Field | Value |
|---|---|
| Source Type | Indian government agricultural research |
| URL | https://icar.org.in and individual institute URLs |
| Authority Level | TIER 1 — national agricultural research system |
| Water-Use Value | HIGH — quantitative irrigation data available for many species |
| Used as | Primary quantitative evidence; crop/horticulture water requirement |

### 4.4 FAO-56

| Field | Value |
|---|---|
| Source Type | International agricultural standard |
| URL | https://www.fao.org/3/X0490E/x0490e00.htm |
| Provider | FAO, Allen et al. |
| Authority Level | HIGH — internationally accepted ET methodology standard |
| Water-Use Value | HIGH — Kc values and ET framework; applicable globally when climate data provided |
| Used as | Irrigation calculation framework; Kc comparison reference; NOT primary Indian classifier |

### 4.5 WUCOLS V

| Field | Value |
|---|---|
| Source Type | California landscape water-use classification |
| URL | https://ucanr.edu/sites/WUCOLS/ |
| Provider | UC Cooperative Extension / CDFA |
| Authority Level | HIGH for California; NOT authoritative for India |
| Water-Use Value | MEDIUM — California-specific; useful as comparison only |
| Used as | Cross-check reference ONLY; not labeling authority for SWaMS India |

---

## 5. Source Priority Matrix

| Rank | Source | Role | Authority |
|---|---|---|---|
| 1 | CPWD | Indian landscape plant recommendation | TIER 1 |
| 2 | GRIHA | Indian agro-climatic zones + native species | TIER 1 |
| 3 | ICAR ecosystem | Quantitative Indian water-use data | TIER 1 |
| 4 | BSI | Indian native status verification | TIER 1 (floristic) |
| 5 | FAO-56 | ET/Kc reference framework | TIER 2 |
| 6 | Peer-reviewed Indian research | Quantitative experimental evidence | TIER 2 |
| 7 | GBIF | Image source with occurrence data | Image source |
| 8 | iNaturalist | Image source with field photos | Image source |
| 9 | Wikimedia Commons | Supplementary image source | Image source |
| 10 | Pl@ntNet | Supplementary image source | Image source |
| 11 | WUCOLS | Cross-check reference only | CROSS-CHECK |
| 12 | Kaggle | Supplementary images (verified) | Image source (low trust) |
| 13 | Roboflow | Supplementary images (verified) | Image source (low trust) |

---

## 6. Sources Excluded

| Source | Reason for Exclusion |
|---|---|
| Nursery websites/catalogs | Qualitative marketing descriptions; unreliable water-use claims |
| Gardening blogs (general) | No scientific or institutional authority |
| YouTube gardening videos | No peer review; no verifiable evidence |
| Social media posts | No authority; no verifiable evidence |
| AI-generated descriptions | Cannot be verified; no primary evidence |
| PlantVillage dataset | Disease-classification dataset; creates disease-class correlation in training |
| iPlant India (app) | Identification app; no water-use authority |
| Wikipedia (as primary source) | Secondary compilation; must trace to original sources |
| Amazon/Nursery product pages | Commercial; no scientific validity |

---

## 7. License Summary

| Source | Default Reuse Terms | Must Verify Per? | Safe Assumption? |
|---|---|---|---|
| GBIF occurrence data | CC BY 4.0 / CC0 | Image level | NO — images vary |
| iNaturalist observations | Varies (CC BY, CC BY-NC, ARR) | Observation level | NO |
| Wikimedia Commons | Varies (CC, public domain, ARR) | File level | NO |
| Pl@ntNet | CC BY-SA 2.0 (default) | API terms + image | NO |
| Kaggle datasets | Dataset-level license | Dataset level | NO |
| Roboflow Universe | Project-level license | Project level | NO |

---

## 8. References

1. GBIF.org — Data use agreement — https://www.gbif.org/terms/data-user
2. iNaturalist — Terms of service / licensing — https://www.inaturalist.org/pages/terms
3. Wikimedia Commons — Licensing — https://commons.wikimedia.org/wiki/Commons:Licensing
4. Pl@ntNet — API terms — https://my.plantnet.org/usage
5. Kaggle — Dataset licenses — https://www.kaggle.com/docs/datasets
6. Roboflow Universe — Terms of service — https://universe.roboflow.com
