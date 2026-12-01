# SabkhaGuard Vision

SabkhaGuard Vision is a Ma Hawa Environment Award prototype for screening agricultural stress in the Liwa Crescent, Al Dhafra, UAE. This repository implements the imagery, soil-data acquisition and first Random Forest baseline for section 12, step 1 of the project plan.

## First Liwa run

- Downloaded and processed 12 Sentinel-2 scenes for each January–March season from 2024 to 2026. The local run used Earth Search at 60 m because Earth Engine credentials were unavailable. The Earth Engine export workflow is included below.
- Downloaded 134 public EAD soil salinity polygons. The 2026 Random Forest trained on 158 pixels from 13 mapped polygons and reserved 11 geographically separated pixels from five other polygons. It produced low and high mapped-class predictions across 20,972 candidate agricultural pixels.
- A validated three-class map and a Random Forest–U-Net comparison require dated, georeferenced soil measurements. The public polygon layer has just one moderate-class polygon, which cannot represent both sides of the geographic split.

## Data sources

| Input | Dataset and coverage | How it is used |
| --- | --- | --- |
| Satellite imagery | Copernicus Sentinel-2 Level-2A surface reflectance. January–March composites for 2024, 2025 and 2026. [Google Earth Engine catalogue](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) · [Earth Search download](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md) | Blue, green, red, near infrared and two shortwave infrared bands. |
| Soil salinity polygons | Environment Agency – Abu Dhabi (EAD), `SoilSalinity0_50cm`, Abu Dhabi Spatial Data Infrastructure layer 181. The Liwa query returns 134 intersecting polygons. [Layer metadata and query](https://arcgis.sdi.abudhabi.ae/agspublish/rest/services/OpenData/ADSDI_OpenData/MapServer/181) | Historical mapped categories for a weak-label Random Forest experiment. Metadata describes conversion from measured soil EC (1:1) to estimated ECe. The public records lack measurement coordinates, sample dates and validation metadata. |
| Field measurements | EAD lists **Soil Sampling Locations** and **Soil Salinity and Sodium Hazard 0–25 cm Depth Layer Farm Areas**. The management plan documents the farm survey. A downloadable export of dated, georeferenced Liwa ECe measurements has yet to be verified. [EAD soil catalogue](https://edp.ead.ae/map/Catalogue/SOIL) · [EAD Soil Salinity Management Plan](https://ead.gov.ae/-/media/Project/EAD/EAD/Documents/Resources/Soil-Salinity-Management-Plan.pdf) | Needed to train and independently evaluate the field-measurement baseline and compare it with U-Net. |
| Candidate agricultural pixels | ESA WorldCover 2021 v200 cropland (40) and tree cover (10). Tree cover helps include date-palm groves and can also include nonfarm trees. [ESA WorldCover product manual](https://worldcover2021.esa.int/data/docs/WorldCover_PUM_V2.0.pdf) | Approximate mask. Use `--farm-mask` with verified WGS84 farm polygons for a farm-specific result. |

The analysis uses a working WGS84 bounding box of `[53.3, 22.95, 54.6, 23.5]` (west, south, east, north) and projects to UTM zone 39N. The workflow retains clear Sentinel-2 Scene Classification Layer pixels (vegetation, bare soil and water), aligns the bands and takes a seasonal median before computing the indices. Earth Engine uses a 20 m grid. The Earth Search fallback uses a coarser grid and selects two low-cloud scenes per tile with the reflectance offset already applied. It scales those scenes using the published scale factor. [Earth Search’s offset metadata issue](https://github.com/Element84/earth-search/issues/71)

| Indicator | Formula | Interpretation |
| --- | --- | --- |
| NDVI | `(B8 − B4) / (B8 + B4)` | Vegetation greenness |
| NDMI | `(B8 − B11) / (B8 + B11)` | Canopy moisture proxy |
| SI1 | `sqrt(B2 × B4)` using nonnegative reflectance | Surface brightness proxy sensitive to salt and other bright materials |

The index calculations floor negative reflectance at zero and mask ratios with a zero denominator. Crop type, irrigation, phenology and bright sand can all influence these indices. Interpreting a stress signal as root-zone salinity requires field measurements. [Sentinel-2 salinity indicator study](https://www.mdpi.com/2073-445X/12/9/1680)

## Reproduce step 1

Use Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m sabkhaguard.datasets soil
```

### Get satellite imagery from Earth Engine

Enable Earth Engine for a Google Cloud project you can use. Authenticate, start the exports and download the three GeoTIFFs from the `SabkhaGuard` folder in Google Drive into `data/raw/`. [Earth Engine authentication guide](https://developers.google.com/earth-engine/guides/auth)

```bash
earthengine authenticate
python -m sabkhaguard.datasets gee --project YOUR_GOOGLE_CLOUD_PROJECT
```

To download the public Copernicus data without an Earth Engine account, use Earth Search. Each annual GeoTIFF has a JSON manifest with its scene IDs and dates.

```bash
python -m sabkhaguard.datasets stac
```

### Produce screening layers and fit the experimental model

The examples use the Earth Search export. For an Earth Engine export, set `imagery` to `data/raw/liwa-gee-2026.tif`.

```bash
imagery=data/raw/liwa-stac-2026.tif
for year in 2024 2025 2026; do
  python -m sabkhaguard.baseline screen --imagery "data/raw/liwa-stac-$year.tif" --output "outputs/$year"
done
python -m sabkhaguard.baseline mapped --imagery "$imagery" --binary --output outputs/2026
```

- `liwa_screening_indices.tif` contains NDVI, NDMI and SI1 over the candidate agriculture mask.
- The mapped dataset contains 19 non-saline polygons, one slightly saline polygon, 13 strongly saline polygons and 101 very strongly saline polygons. The single moderate-class polygon cannot support an independent geographic evaluation. `--binary` fits the two represented extremes and saves `rf_ead_experiment.joblib`, a class GeoTIFF and a JSON report. The `mapped_holdout_metrics` section reports agreement with historical mapped classes alongside the spatial split and sample counts.

### 2026 mapped holdout results

The model matched the EAD map for all 11 held-out pixels from five polygons. Macro F1 and macro IoU were both 1.00. The small holdout, especially the three high-class pixels, limits what this result says about performance on other farms. Field accuracy remains unknown.

| EAD class | Predicted low | Predicted high | Precision | Recall | F1 | IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 8 | 0 | 1.00 | 1.00 | 1.00 | 1.00 |
| High | 0 | 3 | 1.00 | 1.00 | 1.00 | 1.00 |

### Train the three-class model on measured ECe

Use the [field CSV template](data/field-salinity-template.csv). Request or obtain Liwa farm sample IDs, farm IDs, longitude and latitude in WGS84, dates, sampling depths and saturated-paste electrical conductivity (`ECe`, in dS/m) with its measurement method. Use a survey date that overlaps an imagery season. The classifier accepts 0–25 cm by default or 0–50 cm with `--depth-bottom 50`. The imagery and measurement interval in the example is January 1 to March 31, 2026. Electric conductivity from groundwater and other soil extraction methods needs its own schema and method-specific interpretation.

```bash
python -m sabkhaguard.baseline field \
  --imagery data/raw/liwa-stac-2026.tif \
  --labels data/raw/liwa-field-ece.csv --year 2026 --output outputs/field-2026
```

The project groups ECe into low (`<4 dS/m`), moderate (`4–<16 dS/m`) and high (`≥16 dS/m`). These are prototype class boundaries derived by grouping the survey intervals. The evaluation holds out 5 km blocks, excludes shared farms and removes training samples within 1 km of held-out samples. Every class must appear in both sets. The outputs are a model file, a GeoTIFF with class codes `1` (low), `2` (moderate), `3` (high) and `0` (no data), and a JSON report with precision, recall, F1, IoU and a confusion matrix. Metrics evaluate sampled pixels at the chosen depth. Reuse the held-out geography when comparing with U-Net.
