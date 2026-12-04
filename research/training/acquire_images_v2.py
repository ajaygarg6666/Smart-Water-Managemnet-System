"""
SWaMS India — Image Acquisition v2 (scale-up, leakage-aware)
============================================================
Improvements over acquire_dataset.py (pilot):
  * ONE photo per observation (no sibling photos that leak across splits)
  * per-observer cap (limits photographer / site memorisation)
  * iNaturalist (India, research grade, open licences) is the main source
  * GBIF is used only for NON-iNaturalist datasets (iNat records in GBIF are
    the same photos and would only create cross-platform duplicates)
  * Wikimedia Commons images are fetched into a separate `source_heldout`
    pool: they are NEVER trained on and form the source-held-out test.
  * Every row carries `group_id` (observation) and `observer`.

Output: raw_images/<CLASS>/<taxon_id>/<image_id>.jpg
        metadata/image_manifest.csv, metadata/license_manifest.csv (rewritten)
"""
import argparse, csv, re, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import requests

INAT = "https://api.inaturalist.org/v1/observations"
GBIF = "https://api.gbif.org/v1/occurrence/search"
COMMONS = "https://commons.wikimedia.org/w/api.php"
GBIF_INAT_DATASET = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"
HEADERS = {"User-Agent": "SWaMS-India-Capstone/1.0 (academic research; contact abhayjeet9988@gmail.com)"}
OPEN_LIC = {"cc0", "cc-by", "cc-by-sa"}

MANIFEST_FIELDS = [
    "image_id", "filepath", "class", "taxon_id", "accepted_botanical_name", "common_name",
    "plant_type", "india_status", "source_platform", "source_dataset", "source_project_id",
    "source_record_id", "source_url", "image_url", "creator", "rights_holder", "license",
    "license_url", "attribution_required", "dataset_version", "retrieval_date", "country",
    "state", "district", "agro_climatic_zone", "latitude", "longitude", "date_taken", "season",
    "indoor_outdoor", "quality_status", "license_status", "taxonomy_status", "wucols_status",
    "human_verified", "verification_notes", "split", "group_id", "observer", "pool",
]
LICENSE_FIELDS = [
    "image_id", "filepath", "class", "taxon_id", "accepted_botanical_name", "source_platform",
    "source_record_id", "creator", "rights_holder", "license", "license_url", "attribution_text",
    "attribution_required", "commercial_use_permitted", "modification_permitted",
    "redistribution_permitted", "license_verified", "verification_method", "verifier",
    "verification_date", "license_status", "notes",
]

_rl = threading.Lock()
_last = [0.0]


def get_json(url, params, min_gap=1.1, tries=4):
    for k in range(tries):
        with _rl:  # global polite rate limit for API calls
            wait = min_gap - (time.time() - _last[0])
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=40)
            if r.status_code == 429:
                time.sleep(10 * (k + 1)); continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            time.sleep(3 * (k + 1))
    return None


def download(url, dest: Path):
    for _ in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=40)
            if r.status_code == 200 and len(r.content) > 3000:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(r.content)
                return True
        except Exception:
            time.sleep(2)
    return False


def lic_url(code):
    c = code.lower()
    return {"cc0": "https://creativecommons.org/publicdomain/zero/1.0/",
            "cc-by": "https://creativecommons.org/licenses/by/4.0/",
            "cc-by-sa": "https://creativecommons.org/licenses/by-sa/4.0/"}.get(c, "")


# iNaturalist names for cultivated hybrids / taxa that have no India records under the catalog name.
# (query name, require captive/cultivated observations)
# Cultivated plants are never "research grade" on iNaturalist (captive => casual), so these use the
# iNaturalist taxon id (genus / hybrid) with captive=true and quality_grade=casual. Labels are therefore
# genus-/hybrid-level and NOT community-verified to species -> flagged in verification_notes.
INAT_ALIAS = {
    "Rosa hybrida": ("Rosa", 53438),
    "Chrysanthemum morifolium": ("Chrysanthemum", 53808),
    "Pelargonium hortorum": ("Pelargonium", 72281),
}
INDIA_BOX = (6.0, 37.5, 67.5, 98.5)   # lat_min, lat_max, lon_min, lon_max


def in_india(lat, lon):
    try:
        return INDIA_BOX[0] <= float(lat) <= INDIA_BOX[1] and INDIA_BOX[2] <= float(lon) <= INDIA_BOX[3]
    except (TypeError, ValueError):
        return False


def cands_inat(name, want, per_observer, india=True, seen_obs=None, pages=4):
    """Candidate (one photo / observation) list from iNaturalist.
    india=True restricts to India (place_id 6681); india=False = worldwide top-up."""
    qname, alias_id = INAT_ALIAS.get(name, (name, None))
    out, obs_count = [], {}
    seen_obs = set() if seen_obs is None else seen_obs
    for page in range(1, pages + 1):
        params = {
            "taxon_name": qname, "quality_grade": "research",
            "photos": "true", "photo_license": "cc0,cc-by,cc-by-sa", "per_page": 200,
            "page": page, "order_by": "random",
        }
        if india:
            params["place_id"] = 6681
        if alias_id:
            params.pop("taxon_name"); params["taxon_id"] = alias_id
            params["captive"] = "true"; params["quality_grade"] = "casual"
        d = get_json(INAT, params)
        if not d or not d.get("results"):
            break
        for o in d["results"]:
            if o["id"] in seen_obs or not o.get("photos"):
                continue
            tn = (o.get("taxon") or {}).get("name", "")
            if tn and name.split()[0] not in tn:  # taxonomy sanity check (genus must match)
                continue
            p = o["photos"][0]
            lic = (p.get("license_code") or "").lower()
            if lic not in OPEN_LIC:
                continue
            user = (o.get("user") or {}).get("login", "")
            if obs_count.get(user, 0) >= per_observer:
                continue
            seen_obs.add(o["id"]); obs_count[user] = obs_count.get(user, 0) + 1
            coords = (o.get("geojson") or {}).get("coordinates") or ["", ""]
            out.append(dict(
                platform="iNaturalist", dataset="Research Grade Observations", rec=str(o["id"]),
                url=p["url"].replace("square", "medium"), fallback=p["url"].replace("square", "small"),
                page=o.get("uri", ""), creator=(o.get("user") or {}).get("name") or user,
                observer=user, lic=lic, state=o.get("place_guess", ""), lat=coords[1], lon=coords[0],
                taken=o.get("observed_on", ""), group=f"INAT_{o['id']}",
                country="IN" if (india or in_india(coords[1], coords[0])) else "NON-IN"))
        if len(out) >= want or d.get("total_results", 0) <= page * 200:
            break
    return out[:want]


def cands_gbif(name, want):
    out = []
    d = get_json(GBIF, {"scientificName": name, "country": "IN", "mediaType": "StillImage",
                        "limit": 100, "hasCoordinate": "false"})
    for r in (d or {}).get("results", []):
        if r.get("datasetKey") == GBIF_INAT_DATASET:
            continue
        for m in r.get("media", []):
            lic = (m.get("license") or r.get("license") or "").lower()
            ok = ("publicdomain/zero" in lic) or re.search(r"licenses/by(-sa)?/", lic)
            if m.get("type") == "StillImage" and m.get("identifier") and ok:
                out.append(dict(
                    platform="GBIF", dataset=r.get("datasetName", ""), rec=str(r["gbifID"]),
                    url=m["identifier"], fallback=m["identifier"],
                    page=f"https://www.gbif.org/occurrence/{r['gbifID']}",
                    creator=m.get("creator", ""), observer=m.get("creator", "") or str(r.get("datasetKey")),
                    lic="cc0" if "zero" in lic else ("cc-by-sa" if "by-sa" in lic else "cc-by"),
                    state=r.get("stateProvince", ""), lat=r.get("decimalLatitude", ""),
                    lon=r.get("decimalLongitude", ""), taken=r.get("eventDate", ""),
                    group=f"GBIF_{r['gbifID']}"))
                break
        if len(out) >= want:
            break
    return out


def cands_commons(name, want):
    out = []
    d = get_json(COMMONS, {
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
        "gsrsearch": f'"{name}" filetype:bitmap', "gsrlimit": 50, "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": 800})
    for pg in ((d or {}).get("query") or {}).get("pages", {}).values():
        ii = (pg.get("imageinfo") or [{}])[0]
        md = ii.get("extmetadata", {})
        ls = md.get("LicenseShortName", {}).get("value", "").lower()
        if not (ls.startswith("cc by") and "nc" not in ls and "nd" not in ls) and ls not in ("cc0", "public domain"):
            continue
        title = pg.get("title", "").lower()
        if any(b in title for b in ("map", "herbarium", "diagram", "drawing", "illustration", "logo", "stamp", "seed", "pollen")):
            continue
        desc = (md.get("ImageDescription", {}).get("value", "") + title).lower()
        if name.split()[0].lower() not in desc:
            continue
        url = ii.get("thumburl") or ii.get("url")
        if not url:
            continue
        creator = re.sub("<[^>]+>", "", md.get("Artist", {}).get("value", "")).strip()
        out.append(dict(
            platform="Wikimedia", dataset="Wikimedia Commons", rec=str(pg["pageid"]), url=url,
            fallback=url, page=ii.get("descriptionurl", ""), creator=creator, observer=creator,
            lic=ls.replace(" ", "-").replace("cc-by-4.0", "cc-by").replace("cc-by-sa-4.0", "cc-by-sa"),
            state="", lat="", lon="", taken="", group=f"WM_{pg['pageid']}"))
        if len(out) >= want:
            break
    return out


def process_taxon(t, args, out_root, today):
    cls, tid, name = t["swams_class"], t["taxon_id"], t["accepted_botanical_name"]
    want = args.targets[cls]
    work = []
    seen = set()
    inat = cands_inat(name, int(want * 1.15), args.per_observer, india=True, seen_obs=seen)
    if len(inat) < want and not args.india_only:   # worldwide top-up for scarce taxa
        inat += cands_inat(name, int(want * 1.15) - len(inat), args.per_observer,
                           india=False, seen_obs=seen, pages=3)
    for c in inat:
        c["pool"] = "main"
        c.setdefault("country", "IN")
    work += inat
    if len(inat) < want:  # top-up from non-iNat GBIF datasets
        g = cands_gbif(name, want - len(inat))
        for c in g:
            c["pool"] = "main"
            c["country"] = "IN"
        work += g
    for c in cands_commons(name, args.heldout_per_taxon):
        c["pool"] = "source_heldout"
        c["country"] = "UNKNOWN"
        work.append(c)

    def fetch(c):
        sub = "source_heldout" if c["pool"] == "source_heldout" else cls
        c["iid"] = f"{c['platform'][:4].upper()}_{c['rec']}"
        c["dest"] = out_root / sub / tid / f"{c['iid']}.jpg"
        c["ok"] = c["dest"].exists() or download(c["url"], c["dest"]) or download(c["fallback"], c["dest"])
        return c

    with ThreadPoolExecutor(8) as dl:
        work = list(dl.map(fetch, work))

    rows, lrows, n = [], [], {"main": 0, "source_heldout": 0}
    for c in work:
        pool = c["pool"]
        if not c["ok"] or n[pool] >= (want if pool == "main" else args.heldout_per_taxon) * 1.15:
            continue
        iid, dest = c["iid"], c["dest"]
        n[pool] += 1
        fp = str(dest.relative_to(out_root.parent)).replace("\\", "/")
        licv = c["lic"]
        row = {k: "" for k in MANIFEST_FIELDS}
        row.update(
            image_id=iid, filepath=fp, **{"class": cls}, taxon_id=tid, accepted_botanical_name=name,
            common_name=t.get("common_name", ""), plant_type=t.get("plant_type", ""),
            india_status=t.get("india_status", ""), source_platform=c["platform"],
            source_dataset=c["dataset"], source_record_id=c["rec"], source_url=c["page"],
            image_url=c["url"], creator=c["creator"], rights_holder=c["creator"], license=licv,
            license_url=lic_url(licv), attribution_required="YES", dataset_version="2.0",
            retrieval_date=today, country=c["country"], state=c["state"], latitude=c["lat"], longitude=c["lon"],
            date_taken=c["taken"], agro_climatic_zone=t.get("agro_climatic_zones", ""),
            indoor_outdoor="OUTDOOR", quality_status="OK", license_status="APPROVED",
            taxonomy_status="APPROVED", wucols_status=t.get("wucols_comparison", ""),
            human_verified="NO",
            verification_notes=f"auto v2; pool={pool}" + ("; cultivated, genus-level ID (casual grade)" if name in INAT_ALIAS and pool == "main" else ""),
            group_id=c["group"], observer=c["observer"], pool=pool)
        rows.append(row)
        lrows.append(dict(
            image_id=iid, filepath=fp, **{"class": cls}, taxon_id=tid, accepted_botanical_name=name,
            source_platform=c["platform"], source_record_id=c["rec"], creator=c["creator"],
            rights_holder=c["creator"], license=licv, license_url=lic_url(licv),
            attribution_text=f"Photo by {c['creator'] or 'unknown'}, {licv.upper()}, via {c['platform']}",
            attribution_required="YES", commercial_use_permitted="YES", modification_permitted="YES",
            redistribution_permitted="YES", license_verified="YES", verification_method="API_FIELD",
            verifier="AUTO_PIPELINE", verification_date=today, license_status="APPROVED",
            notes=f"pool={pool}"))
    n_in = sum(1 for r in rows if r["pool"] == "main" and r["country"] == "IN")
    print(f"[{cls}] {tid} {name}: main={n['main']} (India={n_in}) heldout={n['source_heldout']}", flush=True)
    return rows, lrows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="metadata/species_catalog.csv")
    ap.add_argument("--output_dir", default="raw_images")
    ap.add_argument("--targets", default="VL=90,L=70,M=60,H=110", help="images per taxon by class")
    ap.add_argument("--per_observer", type=int, default=5)
    ap.add_argument("--heldout_per_taxon", type=int, default=12)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--append", action="store_true", help="merge into existing manifests (replace re-fetched taxa)")
    ap.add_argument("--india_only", action="store_true", help="disable worldwide top-up")
    args = ap.parse_args()
    args.targets = {k: int(v) for k, v in (x.split("=") for x in args.targets.split(","))}

    taxa = list(csv.DictReader(open(args.catalog, encoding="utf-8")))
    if args.only:
        taxa = [t for t in taxa if t["taxon_id"] in args.only]
    out_root = Path(args.output_dir)
    today = str(date.today())
    allm, alll = [], []
    with ThreadPoolExecutor(args.workers) as ex:
        for rows, lrows in ex.map(lambda t: process_taxon(t, args, out_root, today), taxa):
            allm += rows; alll += lrows
    if args.append:
        done = {t["taxon_id"] for t in taxa}
        for path, new in (("metadata/image_manifest.csv", allm), ("metadata/license_manifest.csv", alll)):
            old = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["taxon_id"] not in done]
            new[:0] = old
    for path, fields, data in (("metadata/image_manifest.csv", MANIFEST_FIELDS, allm),
                               ("metadata/license_manifest.csv", LICENSE_FIELDS, alll)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(data)
    print(f"DONE: {len(allm)} images ({sum(r['pool']=='main' for r in allm)} main, "
          f"{sum(r['pool']=='source_heldout' for r in allm)} source-heldout)")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
