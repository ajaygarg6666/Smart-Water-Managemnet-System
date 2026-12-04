# SWaMS India — Image Acquisition Guide
**Version:** 1.0  
**Date:** October 2026  
**Purpose:** Step-by-step guide to acquiring images from approved sources

---

## Prerequisites

```bash
pip install requests pandas pillow tqdm
```

---

## Source 1: GBIF (Primary Source)

### Why GBIF?
- Full occurrence metadata (lat, lon, date, country, observer)
- Taxon-level filtering with accepted scientific names
- Data licensed CC BY 4.0 or CC0 at record level
- Image license varies per observation — must verify per image

### API Setup

```python
import requests
import json
from pathlib import Path

GBIF_MEDIA_API = "https://api.gbif.org/v1/occurrence/search"

def query_gbif_images(
    species_name: str,
    country: str = "IN",      # ISO 3166-1 alpha-2 for India
    media_type: str = "StillImage",
    limit: int = 300,
    offset: int = 0,
) -> list:
    """
    Query GBIF for occurrence records with images from India.
    
    Returns list of occurrence records with media.
    """
    params = {
        "scientificName": species_name,
        "country": country,
        "mediaType": media_type,
        "hasCoordinate": "true",
        "limit": limit,
        "offset": offset,
    }
    response = requests.get(GBIF_MEDIA_API, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
    return data.get("results", [])


def download_gbif_image(media_url: str, output_path: str) -> bool:
    """Download image from GBIF media URL."""
    try:
        response = requests.get(media_url, timeout=30, stream=True)
        response.raise_for_status()
        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"  Download failed: {e}")
        return False


def extract_gbif_metadata(record: dict, media: dict) -> dict:
    """Extract metadata from GBIF occurrence + media record."""
    return {
        "source_platform": "GBIF",
        "source_dataset": record.get("datasetName", ""),
        "source_record_id": str(record.get("gbifID", "")),
        "source_url": f"https://www.gbif.org/occurrence/{record.get('gbifID', '')}",
        "image_url": media.get("identifier", ""),
        "creator": media.get("creator", ""),
        "rights_holder": media.get("rightsHolder", ""),
        "license": media.get("license", ""),
        "attribution_required": "YES",  # Always attribute GBIF data
        "country": record.get("countryCode", ""),
        "state": record.get("stateProvince", ""),
        "district": record.get("county", ""),
        "latitude": record.get("decimalLatitude", ""),
        "longitude": record.get("decimalLongitude", ""),
        "date_taken": record.get("eventDate", ""),
        "accepted_botanical_name": record.get("acceptedScientificName", ""),
    }
```

### License Verification Protocol

```python
# GBIF licenses to ACCEPT:
ACCEPT_LICENSES = [
    "http://creativecommons.org/publicdomain/zero/1.0/",   # CC0
    "http://creativecommons.org/licenses/by/4.0/",          # CC BY 4.0
    "http://creativecommons.org/licenses/by-sa/4.0/",       # CC BY-SA 4.0
    "CC0",
    "CC BY 4.0",
    "CC BY-SA 4.0",
]

# GBIF licenses to REJECT:
REJECT_LICENSES = [
    "http://creativecommons.org/licenses/by-nc/4.0/",       # No commercial use
    "http://creativecommons.org/licenses/by-nc-sa/4.0/",    # No commercial use
    "http://creativecommons.org/licenses/by-nc-nd/4.0/",    # No commercial use
    "ARR",       # All Rights Reserved
    "UNKNOWN",   # Unknown license
]

def check_gbif_license(license_str: str) -> str:
    """
    Returns: 'APPROVED', 'REJECTED', or 'NEEDS_VERIFICATION'
    """
    if not license_str:
        return "REJECTED"
    license_str_lower = license_str.lower()
    for accept in ACCEPT_LICENSES:
        if accept.lower() in license_str_lower:
            return "APPROVED"
    for reject in REJECT_LICENSES:
        if reject.lower() in license_str_lower:
            return "REJECTED"
    return "NEEDS_VERIFICATION"
```

### Full Species Acquisition Example

```python
from tqdm import tqdm

def acquire_gbif_images_for_species(
    taxon_id: str,
    species_name: str,
    swams_class: str,
    output_dir: Path,
    target_count: int = 150,
) -> list:
    """
    Full acquisition pipeline for one species from GBIF.
    Returns list of metadata records.
    """
    species_dir = output_dir / swams_class / taxon_id
    species_dir.mkdir(parents=True, exist_ok=True)
    
    metadata_records = []
    downloaded = 0
    offset = 0
    
    while downloaded < target_count:
        records = query_gbif_images(species_name, offset=offset)
        if not records:
            break
        
        for record in tqdm(records, desc=f"{species_name[:30]}: {downloaded}/{target_count}"):
            if downloaded >= target_count:
                break
            
            media_list = record.get("media", [])
            for media in media_list:
                if media.get("type") != "StillImage":
                    continue
                
                license_status = check_gbif_license(media.get("license", ""))
                if license_status == "REJECTED":
                    continue
                
                image_url = media.get("identifier", "")
                if not image_url:
                    continue
                
                image_id = f"GBIF_{record.get('gbifID', '')}_{downloaded:04d}"
                filename = f"{image_id}.jpg"
                output_path = species_dir / filename
                
                if output_path.exists():
                    downloaded += 1
                    continue
                
                if download_gbif_image(image_url, str(output_path)):
                    meta = extract_gbif_metadata(record, media)
                    meta.update({
                        "image_id": image_id,
                        "filepath": str(output_path.relative_to(output_dir.parent)),
                        "class": swams_class,
                        "taxon_id": taxon_id,
                        "license_status": license_status,
                        "retrieval_date": str(datetime.today().date()),
                    })
                    metadata_records.append(meta)
                    downloaded += 1
        
        offset += len(records)
        if len(records) < 300:
            break  # No more results
    
    print(f"  Acquired {downloaded} images for {species_name}")
    return metadata_records
```

---

## Source 2: iNaturalist

### Why iNaturalist?
- Best field photo quality from Indian photographers
- Research Grade filter ensures community-verified observations
- Rich geographic metadata
- License varies per observation — must verify

### API Setup

```python
INAT_API = "https://api.inaturalist.org/v1/observations"

def query_inat_images(
    taxon_name: str,
    place_id: int = 6681,    # India place ID in iNaturalist
    quality_grade: str = "research",
    photos: bool = True,
    limit: int = 200,
    page: int = 1,
) -> list:
    """
    Query iNaturalist for research-grade observations with photos.
    India place_id = 6681
    """
    params = {
        "taxon_name": taxon_name,
        "place_id": place_id,
        "quality_grade": quality_grade,
        "photos": photos,
        "per_page": limit,
        "page": page,
        "order": "votes",
        "order_by": "votes",
    }
    response = requests.get(INAT_API, params=params, timeout=30)
    response.raise_for_status()
    return response.json().get("results", [])


# iNaturalist licenses to accept (CC0 or CC BY variants)
INAT_ACCEPT_LICENSES = ["cc0", "cc-by", "cc-by-sa"]

def check_inat_license(obs: dict) -> str:
    """Check iNaturalist observation license."""
    license_code = obs.get("license_code", "")
    if not license_code:
        return "REJECTED"
    for accept in INAT_ACCEPT_LICENSES:
        if accept in license_code.lower():
            return "APPROVED"
    return "REJECTED"
```

---

## Source 3: Wikimedia Commons

### Best for
- Professional botanical photographs
- Species that iNaturalist/GBIF coverage is poor
- Well-curated plant images

### Access via API

```python
WIKI_API = "https://commons.wikimedia.org/w/api.php"

def search_wikimedia_images(
    species_name: str,
    limit: int = 50,
) -> list:
    """
    Search Wikimedia Commons for species images.
    Uses the MediaSearch API.
    """
    params = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": 6,  # File namespace
        "gsrsearch": f"File:{species_name}",
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "format": "json",
    }
    response = requests.get(WIKI_API, params=params, timeout=30)
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    return list(pages.values())
```

---

## Acquisition Run Order

Follow this priority order for each species:

```
1. GBIF (India country filter, CC0/CC BY only)
2. iNaturalist (India place_id=6681, research grade, cc0/cc-by only)
3. Wikimedia Commons (if gaps remain after GBIF + iNat)
4. Pl@ntNet API (only after verifying API bulk-use terms)
5. Kaggle datasets (verify individual dataset license; use only if needed)
```

---

## Per-Species Target Counts

| Class | Taxa count | Images per taxon | Class total |
|-------|-----------|-----------------|-------------|
| VL | 11 | 150–200 | ~1,650–2,200 |
| L | 15 | 120–150 | ~1,800–2,250 |
| M | 16 | 120–150 | ~1,920–2,400 |
| H | 8 | 200–250 | ~1,600–2,000 |

After deduplication and quality filtering, expect 10–20% attrition.
Target final retained: **6,000–8,000 images** total.

---

## Metadata Fields to Capture During Acquisition

All fields must be populated in `metadata/image_manifest.csv`:

```
image_id, filepath, class, taxon_id, accepted_botanical_name,
source_platform, source_record_id, source_url, image_url,
creator, rights_holder, license, license_url, attribution_required,
license_status (APPROVED/REJECTED/NEEDS_VERIFICATION),
retrieval_date, country, state, district, latitude, longitude,
date_taken, season
```

Do NOT acquire images without completing license verification per image.

---

## Post-Acquisition Steps

After downloading all candidate images, run the cleaning pipeline:

```bash
python training/data_pipeline.py \
    --image_dir ./raw_images \
    --output_dir ./dataset \
    --manifest_out ./metadata/image_manifest.csv \
    --species_catalog ./metadata/species_catalog.csv
```
