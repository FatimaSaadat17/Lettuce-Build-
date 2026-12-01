# SabkhaGuard Vision

SabkhaGuard Vision is a Ma Hawa Environment Award prototype for screening agricultural stress in the Liwa Crescent, Al Dhafra, UAE. This repository implements imagery and soil-data acquisition, Random Forest and U-Net training, and model comparison and map export for section 12, step 1 of the project plan.

## Download the dataset

- [Prepared training features, about 900 KB](https://github.com/FatimaSaadat17/Lettuce-Build-/releases/download/liwa-data-v1/training_features.npz) for working with the 30,940 seasonal observations and the fixed spatial holdout.
- [Full project data release, about 452 MB](https://github.com/FatimaSaadat17/Lettuce-Build-/releases/tag/liwa-data-v1) for the ten annual composites, the February basemap, the EAD polygons, trained models and dashboard assets.

Clone this repository, then run `python -m sabkhaguard.download_data` from the repository root with Python 3.11 or newer. It fetches and verifies the release pieces and installs the data in the expected folders. Open [dashboard/index.html](dashboard/index.html) to view the results, or follow the [dataset guide](data/README.md) to start training.

## First Liwa run

- Downloaded and processed 12 Sentinel-2 scenes for each January–March season from 2024 to 2026. The local run used Earth Search at 60 m because Earth Engine credentials were unavailable. The Earth Engine export workflow is included below.
- Downloaded 134 public EAD soil salinity polygons. Both models trained on the same 158 labeled pixels from 13 polygons and were evaluated on the same 11 geographically separated pixels from five other polygons. Random Forest led the comparison and was exported as the selected low/high prototype map across 20,972 candidate agricultural pixels.
- A field-validated three-class map remains pending on dated, georeferenced soil measurements. The public layer has one polygon in the prototype’s moderate class, which cannot represent both sides of a geographic split.

## Expanded training and diagnostics

The expanded run pools the January–March 2024, 2025, and 2026 composites (36 Sentinel‑2 scenes). It uses 9,288 seasonal observations at 3,096 distinct training locations from nine EAD polygons. Both models also train on 2026 alone with the same 3,096 locations for comparison. U‑Net uses 89 patches in the one-season run and 267 seasonal patches in the pooled run, with 12 epochs per run.

The split holds out entire EAD polygons, excludes their 5 km blocks and a 1 km buffer from training, and applies the split to every season before fitting. Both runs use a new 82-pixel holdout on the 2026 composite, including three high-class pixels from two polygons.

| Model | 2026-only training F1 | 2026-only holdout F1 | Pooled training F1 | Pooled holdout F1 |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0.986 | 0.491 | 0.986 | 0.491 |
| U-Net | 0.840 | 0.897 | 0.622 | 0.624 |

The table reports macro F1. Training scores also use the 2026 composite for comparability. Random Forest missed all three high-class holdout pixels in both runs. Both U-Net runs detected two, and the pooled U-Net added eight low-to-high errors. The extra imagery did not improve this holdout, and the repeated historical labels do not add independent field measurements. All scores measure agreement with the EAD map.

```bash
python -m sabkhaguard.multiyear --imagery \
  data/raw/liwa-stac-2024.tif data/raw/liwa-stac-2025.tif data/raw/liwa-stac-2026.tif
```

`outputs/2026-expanded/` contains the models and GeoTIFFs for both runs and the full `multiyear_comparison.json` report.

## Ten-year Sentinel-2 archive

The Copernicus catalogue lists **7,871 Level‑2A tile products** intersecting the Liwa study area from 1 December 2016 to 30 November 2026 UTC. Grouping reprocessed versions by satellite, sensing timestamp and tile yields **7,757 distinct tile acquisitions**. The inventory includes product IDs, names and timestamps. A satellite pass can contribute several tiles. [Copernicus catalogue API](https://documentation.dataspace.copernicus.eu/APIs/OData.html)

The local archive contains ten January–March Liwa composites for **2017–2026**, built from 120 Earth Search tile scenes. Each composite uses two scenes per tile, the same 60 m grid, and the same six reflectance bands as the original training runs. Earlier products from before processing baseline 04.00 have no BOA offset. For later products the downloader uses COGs flagged as already offset-adjusted. The GeoTIFFs and per-season scene manifests are stored in `data/raw/`. [Earth Search data catalogue](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md)

The ten composites share the same grid and have usable imagery at 20,915 of the 20,972 pixels in the WorldCover agricultural proxy across all ten seasons.

```bash
python -m sabkhaguard.datasets inventory --start 2016-12-01 --end 2026-12-01 \
  --output data/raw/liwa-sentinel2-10year-inventory.json
python -m sabkhaguard.datasets stac --years 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026
```

## Ten-year training run

The January–March composites for 2017–2026 provide six reflectance bands plus NDVI, NDMI, and SI1. Preprocessing keeps candidate agricultural pixels with finite features in every season and one unambiguous low or high EAD label. The shared training set contains **30,940 seasonal observations at 3,094 locations**. U-Net standardizes its spectral channels using the training pixels and derives patches inside the spatial blocks.

All three comparisons use the same training locations and 82 held-out pixels on the 2026 composite. The 82 test pixels match the earlier three-year holdout. Three test pixels carry high labels, and the same historical EAD polygons supply all ten seasons of labels.

| Training imagery | Random Forest holdout macro F1 | U-Net holdout macro F1 |
| --- | ---: | ---: |
| 2026 | 0.491 | 0.897 |
| 2024–2026 | 0.491 | 0.827 |
| 2017–2026 | 0.491 | 0.897 |

The ten-year U-Net matched 81 of 82 EAD labels, including two of the three high-class pixels, and was selected for the ten-year map. Random Forest matched 79 of 82 and missed all three high-class pixels. The three-year row here is a refit using the ten-year common footprint, which excludes two training locations from the earlier expanded run. These scores measure agreement with the historical EAD map. Field validation remains pending.

```bash
python -m sabkhaguard.multiyear --imagery data/raw/liwa-stac-{2017..2026}.tif \
  --benchmark-seasons 3 --output outputs/2026-ten-year
```

The output folder contains `training_features.npz` with the prepared seasonal arrays, labels, and pixel indices, plus the three runs' models, prediction GeoTIFFs, and `multiyear_comparison.json`.

## Local dashboard preview

After installing `requirements.txt` and producing the February coverage audit and 2026 model comparison, prepare the dashboard and open [dashboard/index.html](dashboard/index.html) in a browser.

```bash
python -m sabkhaguard.dashboard
```

The preview uses the ten-year results when available and falls back to the earlier runs. It displays the pooled maps and Matplotlib plots of training and holdout macro F1 by training window, confusion matrices, U-Net training loss, and class support. Switch between EAD coverage, Random Forest, and U-Net on the map. The generated assets stay under `dashboard/generated/` and can be rebuilt when the source results change.

## Data sources

| Input | Dataset and coverage | How it is used |
| --- | --- | --- |
| Satellite imagery | Copernicus Sentinel-2 Level-2A surface reflectance. January–March composites for 2024, 2025 and 2026. [Google Earth Engine catalogue](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) · [Earth Search download](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md) | Blue, green, red, near infrared and two shortwave infrared bands. |
| Soil salinity polygons | Environment Agency – Abu Dhabi (EAD), `SoilSalinity0_50cm`, Abu Dhabi Spatial Data Infrastructure layer 181. The Liwa query returns 134 intersecting polygons. [Layer metadata and query](https://arcgis.sdi.abudhabi.ae/agspublish/rest/services/OpenData/ADSDI_OpenData/MapServer/181) | Historical mapped categories for the Random Forest and U-Net experiments. Metadata describes conversion from measured soil EC (1:1) to estimated ECe. The public records lack measurement coordinates, sample dates and validation metadata. |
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

### Check one month of imagery against the soil labels

Run the coverage check before acquiring a multi-year archive for a new study area or survey. This pilot used February 2026 Sentinel-2 imagery from Earth Search and the public EAD 0–50 cm salinity polygons. The three seasonal composites in the first run were acquired earlier.

```bash
python -m sabkhaguard.datasets stac --years 2026 --month 2
python -m sabkhaguard.coverage --imagery data/raw/liwa-stac-2026-02.tif \
  --output outputs/coverage-2026-02
```

The geographic overlay uses pixel centers on the 60 m imagery grid. All 20,972 candidate agricultural pixels had usable imagery and exactly one mapped EAD label. That includes 2,787 WorldCover cropland pixels and 18,185 tree-cover pixels. WorldCover is an agricultural proxy. Pass `--farm-mask` with verified farm boundaries for a farm-specific audit.

| Mapped class | Pixels with usable imagery | Distinct EAD polygons |
| --- | ---: | ---: |
| Low | 3,197 | 12 |
| Moderate | 17,754 | 1 |
| High | 21 | 6 |

One moderate polygon accounts for about 85% of the labeled pixels, and the high class has only 21 pixels. The 134 public polygons lack sample dates, so their temporal alignment with Sentinel-2 is unknown. The public layer supports a geographic overlay and an exploratory two-class experiment. A three-class field evaluation requires dated soil ECe measurements distributed across farms and classes.

The audit saves `label_coverage.json` and a color-coded `label_coverage.tif` in `outputs/coverage-2026-02/`. In a GIS, place the coverage GeoTIFF over the monthly Sentinel-2 composite. Green, amber and red show low, moderate and high mapped classes. Gray shows missing labels, purple shows overlapping labels, and blue shows areas without usable imagery.

### Reproduce the seasonal imagery archive

Enable Earth Engine for a Google Cloud project you can use. Authenticate, start the exports and download the three GeoTIFFs from the `SabkhaGuard` folder in Google Drive into `data/raw/`. [Earth Engine authentication guide](https://developers.google.com/earth-engine/guides/auth)

```bash
earthengine authenticate
python -m sabkhaguard.datasets gee --project YOUR_GOOGLE_CLOUD_PROJECT
```

To export a single month in Earth Engine, add `--years 2026 --month 2`. Download `liwa-gee-2026-02.tif` and pass that file to the coverage command.

To download the public Copernicus data without an Earth Engine account, use Earth Search. Each annual GeoTIFF has a JSON manifest with its scene IDs and dates.

```bash
python -m sabkhaguard.datasets stac
```

### Produce screening layers and compare the experimental models

The examples use the Earth Search export. For an Earth Engine export, set `imagery` to `data/raw/liwa-gee-2026.tif`.

```bash
imagery=data/raw/liwa-stac-2026.tif
for year in 2024 2025 2026; do
  python -m sabkhaguard.baseline screen --imagery "data/raw/liwa-stac-$year.tif" --output "outputs/$year"
done
python -m sabkhaguard.baseline mapped --imagery "$imagery" --binary --model compare --output outputs/2026
```

Both models use the same nine spectral features and labeled pixels. U-Net also reads the surrounding imagery and an observation mask in 128 × 128 patches. Patch context stays within each 5 km geographic block so imagery from a held-out block cannot enter a training patch. Unlabeled pixels and padding are ignored by the loss. The 2026 run used ten training patches and 30 epochs. [U-Net paper](https://arxiv.org/abs/1505.04597)

| Output in `outputs/2026/` | Contents |
| --- | --- |
| `liwa_screening_indices.tif` | NDVI, NDMI and SI1 over the candidate agriculture mask |
| `rf_ead_experiment.joblib` and `unet_ead_experiment.pt` | Trained estimators, including channel normalization for U-Net |
| `rf_ead_experiment.tif` and `unet_ead_experiment.tif` | Each model’s low/high predictions |
| `rf_ead_experiment.json` and `unet_ead_experiment.json` | Per-class precision, recall, F1, IoU and confusion matrices |
| `step1_ead_experiment_comparison.json` and `step1_ead_experiment_selected.tif` | Shared holdout results, selection and selected prototype map |

The mapped dataset contains 19 non-saline polygons, one slightly saline polygon, 13 strongly saline polygons and 101 very strongly saline polygons. `--binary` groups the mapped labels into low and high and excludes the single polygon in the prototype’s moderate class. To run one model, use `--model rf` or `--model unet`.

### 2026 mapped holdout results

| Model | EAD map agreement | Macro F1 | Macro IoU | Low pixels matched | High pixels matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 11/11 (100%) | 1.000 | 1.000 | 8/8 | 3/3 |
| U-Net | 8/11 (72.7%) | 0.718 | 0.563 | 5/8 | 3/3 |

Model selection uses macro F1, then macro IoU, then Random Forest on a tie. The same small holdout was used for selection, so the results are exploratory. The scores measure agreement with the historical EAD map. Field accuracy and performance on other farms remain unknown.

### Compare three-class models on measured ECe

Use the [field CSV template](data/field-salinity-template.csv). Request or obtain Liwa farm sample IDs, farm IDs, longitude and latitude in WGS84, dates, sampling depths and saturated-paste electrical conductivity (`ECe`, in dS/m) with its measurement method. Use a survey date that overlaps an imagery season. The classifier accepts 0–25 cm by default or 0–50 cm with `--depth-bottom 50`. The imagery and measurement interval in the example is January 1 to March 31, 2026. Electric conductivity from groundwater and other soil extraction methods needs its own schema and method-specific interpretation.

```bash
python -m sabkhaguard.baseline field \
  --imagery data/raw/liwa-stac-2026.tif \
  --labels data/raw/liwa-field-ece.csv --year 2026 --model compare --output outputs/field-2026
```

The project groups ECe into low (`<4 dS/m`), moderate (`4–<16 dS/m`) and high (`≥16 dS/m`). These are prototype class boundaries derived by grouping the survey intervals. The evaluation holds out 5 km blocks, excludes shared farms and removes training samples within 1 km of held-out samples. Every class must appear in both sets. The field comparison uses the same held-out geography for both models and exports `step1_field_salinity_selected.tif` with codes `1` (low), `2` (moderate), `3` (high) and `0` (no data). Field metrics evaluate sampled pixels at the chosen depth.
