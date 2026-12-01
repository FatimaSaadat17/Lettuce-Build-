# SabkhaGuard Vision

SabkhaGuard Vision is a Ma Hawa Environment Award prototype for screening agricultural stress in the Liwa Crescent, Al Dhafra, UAE. The current dashboard uses U-Net for the soil stress screen, shows the groundwater shortlist, and reports the status of freshwater blending estimates.

- **Step 1 · Agricultural stress.** Sentinel-2 and the historical soil map support an exploratory low/high U-Net screen. Independent soil measurements and geographically distinct moderate examples are still needed for a validated three-class map.
- **Step 2 · Groundwater.** A map overlay shortlisted 25 plots. Current irrigation sources, supplying-well salinity and soil samples are pending.
- **Step 3 · Freshwater blending.** The calculator is implemented. Plot estimates depend on real field measurements, crop targets and irrigation requirements.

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
python -m sabkhaguard.multiyear --model compare --imagery \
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

The default retraining command fits U-Net. Add `--model compare` to reproduce the historical Random Forest comparison. The output folder contains `training_features.npz` with the prepared seasonal arrays, labels, and pixel indices, plus the three runs' models, prediction GeoTIFFs, and `multiyear_comparison.json`.

## Local dashboard preview

After installing `requirements.txt` and producing the February coverage audit and 2026 model comparison, prepare the dashboard and open [dashboard/index.html](dashboard/index.html) in a browser.

```bash
python -m sabkhaguard.dashboard
```

- Start with the short guides to the historical EAD soil labels and the two satellite models.
- Switch between the historical EAD soil map, U-Net screening predictions and satellite greenness (NDVI).
- Open Training plots for U-Net training loss and counts of historical labels. Independent validation and test loss need separate field data.
- Run the groundwater screen, freshwater calculator and climate download to show Steps 2 and 3 and the temperature and humidity context. Prepare the dashboard again after updating those results.
- The preview uses the ten-year U-Net run when available and falls back to the earlier outputs. The repository retains the original Random Forest experiments for reproducibility.

### Liwa weather context

- The local climate archive contains **19,512 hourly records** of 2 m temperature and relative humidity from ERA5-Land for January–March of 2024, 2025 and 2026. The three representative locations along the shortlist use distinct ERA5-Land grid cells.
- These seasonal reanalysis values describe regional conditions. Site-specific Ma Hawa yield still needs production data at the expected operating temperature and humidity. The manufacturer's GEN-L sheet lists 3,300 L/day at 26.6°C and 60% relative humidity. [Open-Meteo historical archive](https://open-meteo.com/en/docs/historical-weather-api) · [Copernicus ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land) · [Ma Hawa GEN-L specifications](https://mahawa.ae/docs/GEN_L/GEN_L_Specs.pdf)

```bash
python -m sabkhaguard.climate
```

The downloader writes `data/raw/liwa-era5-land/hourly.csv` and a monthly `summary.json` with timestamps in Gulf Standard Time.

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

To export a single month in Earth Engine, add `--years 2026 --month 2`. Download `liwa-gee-2026-02.tif` and pass that file to the coverage command. Keep each GeoTIFF next to its generated JSON manifest in `data/raw/` so the coverage and training tools read the export dates and scene count. The current workspace has the Earth Search imagery and needs an authorized Earth Engine project before the Earth Engine exports can run.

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

### Train three-class U-Net on measured ECe when available

Use the [field CSV template](data/field-salinity-template.csv). Request or obtain Liwa farm sample IDs, farm IDs, longitude and latitude in WGS84, dates, sampling depths and saturated-paste electrical conductivity (`ECe`, in dS/m) with its measurement method. Use a survey date that overlaps an imagery season. The classifier accepts 0–25 cm by default or 0–50 cm with `--depth-bottom 50`. The imagery and measurement interval in the example is January 1 to March 31, 2026. Electric conductivity from groundwater and other soil extraction methods needs its own schema and method-specific interpretation.

```bash
python -m sabkhaguard.baseline field \
  --imagery data/raw/liwa-stac-2026.tif \
  --labels data/raw/liwa-field-ece.csv --year 2026 --model unet --output outputs/field-2026
```

The project groups ECe into low (`<4 dS/m`), moderate (`4–<16 dS/m`) and high (`≥16 dS/m`). These are prototype class boundaries derived by grouping the survey intervals. The evaluation holds out 5 km blocks, excludes shared farms and removes training samples within 1 km of held-out samples. Every class must appear in both sets. The trained model exports `step1_field_salinity_selected.tif` with codes `1` (low), `2` (moderate), `3` (high) and `0` (no data). Field metrics evaluate sampled pixels at the chosen depth.

## Step 2 · Groundwater salinity and candidate plots

The screen crosses the selected 2026 U-Net soil map with EAD's **Groundwater Salinity 2017** polygons and AD-SDI's agricultural plots. The groundwater layer was interpolated from total dissolved solids (TDS) sampled in 2016–2017. Agricultural designation and parcel IDs come from the AD-SDI `Plots` layer (`PRIMARYUSEENG=0`). [EAD groundwater layer](https://edp.ead.ae/server/rest/services/Enviroportal/Groundwater/MapServer/2) · [AD-SDI agricultural plot layer](https://arcgis.sdi.abudhabi.ae/agspublish/rest/services/Pub/Generic_Search/MapServer/10)

The screen flags a parcel if at least one 60 m pixel center inside it has a high modeled soil class and falls in an EAD groundwater band starting at **4,000 mg/L TDS** or higher. FAO identifies measured water above 2,000 mg/L as having severe irrigation restrictions. EAD's 1,500–<4,000 mg/L band spans that threshold, so the screen marks those pixels separately. [FAO irrigation water quality guidelines](https://www.fao.org/4/t0234e/T0234E01.htm)

| Liwa screening result | Count |
| --- | ---: |
| Agricultural plots assessed | 6,655 |
| Plots without a modeled soil pixel | 3,602 |
| Plots with modeled soil pixels, all low or moderate | 3,025 |
| High modeled soil and historical groundwater band spanning 2,000 mg/L | 3 |
| High modeled soil and historical groundwater band starting at 4,000 mg/L or higher | 25 |

The historical groundwater map intersects all 6,655 plots. The 25 shortlisted plots contain 60 distinct pixels where both signals overlap, covering approximately 21.6 ha. Soil pixel counts use 60 m pixel centers and inherit the coverage of the selected soil map.

EAD lists 147 monitoring wells in the study area. Eleven agricultural plots contain a public monitoring well, and all 25 shortlisted plots have zero listed wells inside their boundaries. The public points supply location and name. The nearest-well distance is measured from the parcel to the nearest listed well in the study area. Irrigation sources, current well TDS and measured soil salinity still require plot-level records before evaluating freshwater supplementation. [EAD monitoring wells layer](https://edp.ead.ae/server/rest/services/Enviroportal/Groundwater/MapServer/0)

A separate check matched the published coordinates of 41 groundwater sampling sites from March 2018 to the parcel boundaries. One fell inside a shortlisted plot, **38290**, at sample site **25**. This is a lead for requesting the current well record. The published site provides evidence of historical sampling at that location. [Liwa groundwater study, Table 1](https://www.mdpi.com/2073-4441/12/10/2816)

```bash
python -m sabkhaguard.groundwater fetch
python -m sabkhaguard.groundwater screen
```

`outputs/step2-groundwater/` contains the following files.

- `all_plots.csv` and `all_plots.geojson` contain each parcel's status, soil pixel counts by class, groundwater bands intersecting its boundary, and proximity to the public monitoring network. Monitoring well fields are blank if the well layer is unavailable.
- `candidate_plots.csv` and `candidate_plots.geojson` contain the ranked shortlist. Ranking uses the number of overlapping cells, then their share of modeled pixels in each parcel. `coordinate_basis` identifies whether the CSV location marks an overlap pixel center, a high-soil pixel center, or a representative interior point.
- `plot_verification.csv` lists the 25 plots flagged by the map overlay and has fields for the irrigation source, well test, and soil test. The coordinates in `longitude` and `latitude` locate the modeled overlap. Enter actual sampling coordinates in the separate soil fields.
- `overlap_preview.png`, `groundwater_tds_classes.tif`, `soil_groundwater_overlap.tif`, and `screening_summary.json` show the overlay and aggregate counts.

### Verify the shortlisted plots

- Share the plot IDs and boundaries with EAD or farm managers using the [draft records request](data/ead-verification-request.md). Keep a separate working copy of `plot_verification.csv` for the returned records.
- **Irrigation source.** Record which source supplies each plot, the confirmation date, and a reference to the owner confirmation or operating record. For groundwater, record the supplying well ID. Note any additional wells or blended sources.
- **Well salinity.** Ask for the latest dated test from the supplying well, with TDS in mg/L and water electrical conductivity (ECw) in dS/m if available. Record the sample point and report reference so a blended outlet or a nearby monitoring well can be distinguished from the supplying well.
- **Soil salinity.** Ask for a lab report with saturated-paste electrical conductivity (ECe) in dS/m, the sample ID, date, coordinates, and depth. For additional soil samples, use one row per sample in the [field salinity template](data/field-salinity-template.csv), retaining the plot-to-farm link. EAD lists a research No Objection Certificate for new physical sampling. [FAO soil measurement guidance](https://www.fao.org/4/t0667e/t0667e05.htm) · [EAD research sampling guidance](https://www.ead.gov.ae/en/Research-Hub/No-Objection-Certificate)
- **Update the screen.** Pass the working worksheet or [irrigation CSV](data/plot-irrigation-template.csv) to `python -m sabkhaguard.groundwater screen --irrigation-records PATH`. This reads the plot ID, water source, well ID, ISO sample date, and measured TDS. It prioritizes high-soil plots with reported groundwater use and a linked reading above 2,000 mg/L. The field worksheet retains the original map matches for follow-up, and the soil reports need separate review for recency and representativeness.

## Step 3 · Estimate freshwater blending

- Run `python -m sabkhaguard.blending` after the groundwater screen to produce `outputs/step3-blending/blending_results.csv` and its summary. The current list has 25 pending plots and zero plot estimates.
- Give the calculator a completed field worksheet with `--verification PATH` and a completed [blending inputs CSV](data/blending-input-template.csv) with `--inputs PATH`. Enter the crop-appropriate irrigation target, daily irrigation demand, and measured conductivity of the actual Ma Hawa water. Use dS/m for water conductivity and liters per day for the demand. The reference fields identify the records behind those values.
- The calculator checks the reported source, supplying-well test, and a dated soil sample within the parcel. Pass `--sampled-since YYYY-MM-DD` to specify the oldest field evidence accepted for the assessment.
- For a reachable target, it approximates the freshwater share as `(well ECw − target ECw) / (well ECw − Ma Hawa ECw)` and applies that share to a fixed daily irrigation demand. Output includes the freshwater-to-groundwater ratio and liters per day for each source. Field records and the crop-specific target still need review before applying an estimate.

### Mock prototype walkthrough

- The dashboard includes a separate mock scenario so Steps 2 and 3 can be demonstrated before field records arrive.
- The 25 plot IDs, plot coordinates and historical EAD groundwater bands come from the screening output.
- The irrigation sources, supplying-well IDs, well TDS, well ECw, soil ECe, sample dates, sample references, target ECw, irrigation demand and Ma Hawa ECw are synthetic.
- Every mock reference is labeled `MOCK-PROTOTYPE-ONLY`. Every mock blending result has `data_status=mock`.
- These values demonstrate data flow and calculations. They cannot support farm decisions, model validation, field claims or Ma Hawa equipment sizing.

```bash
python -m sabkhaguard.mock_data
python -m sabkhaguard.blending \
  --verification data/mock/plot_verification_mock.csv \
  --inputs data/mock/blending_inputs_mock.csv \
  --data-status mock --sampled-since 2026-01-01 \
  --output outputs/step3-mock
python -m sabkhaguard.dashboard
```

- [Mock field records](data/mock/plot_verification_mock.csv) contain fictional irrigation, well and soil checks for every shortlisted plot.
- [Mock blending inputs](data/mock/blending_inputs_mock.csv) contain fictional target salinity, irrigation demand and Ma Hawa water salinity.
- `outputs/step3-mock/blending_results.csv` contains the resulting 25 demonstration estimates.
