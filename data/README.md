# Liwa dataset guide

The [Liwa data release](https://github.com/FatimaSaadat17/Lettuce-Build-/releases/tag/liwa-data-v1) contains the data and outputs for the 2017–2026 experiment.

| Download | Contents |
| --- | --- |
| [training_features.npz](https://github.com/FatimaSaadat17/Lettuce-Build-/releases/download/liwa-data-v1/training_features.npz) | Prepared spectral features, EAD labels, geographic split, and pixel indices |
| [multiyear_comparison.json](https://github.com/FatimaSaadat17/Lettuce-Build-/releases/download/liwa-data-v1/multiyear_comparison.json) | Training windows, sample counts, geographic split, model metrics, and confusion matrices |
| [Full bundle parts and manifest](https://github.com/FatimaSaadat17/Lettuce-Build-/releases/tag/liwa-data-v1) | Aligned Sentinel‑2 GeoTIFFs and scene manifests, catalog inventory, EAD GeoJSON, prepared features, model weights and predictions, coverage audit, and ready-to-view dashboard assets |
| [SHA256SUMS.txt](https://github.com/FatimaSaadat17/Lettuce-Build-/releases/download/liwa-data-v1/SHA256SUMS.txt) | SHA‑256 hashes for the standalone files and assembled ZIP |

## Start with the full bundle

Clone the repository using Git or extract the source ZIP from the release page. Open a terminal in the repository root and run the downloader with Python 3.11 or newer. It uses the standard library and checks the SHA‑256 of every part and the assembled ZIP before extracting.

```bash
python -m sabkhaguard.download_data
```

The archive places files in the folders already expected by the code. Open `dashboard/index.html` to view the existing results. To install dependencies and regenerate the dashboard assets, use the commands below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m sabkhaguard.dashboard
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. To rerun preprocessing, training or the label coverage audit, use the commands in the [project README](../README.md).

For standalone files, run `shasum -a 256 training_features.npz` on macOS or `Get-FileHash training_features.npz -Algorithm SHA256` in PowerShell and compare the result with `SHA256SUMS.txt`.

## Work with the compact training dataset

Save the standalone NPZ as `training_features.npz` in your working directory, or use `outputs/2026-ten-year/training_features.npz` after extracting the full bundle. The ten-year example below uses the existing geographic holdout to fit and score a Random Forest from the NPZ alone. Run it from the repository root after installing the dependencies.

```python
import numpy as np

from sabkhaguard.baseline import fit_forest, scores

with np.load("training_features.npz", allow_pickle=False) as dataset:
    features = dataset["training_features"]
    train_x = features.reshape(-1, features.shape[-1])
    train_y = np.tile(dataset["training_labels"], features.shape[0])
    forest = fit_forest(train_x, train_y)
    predictions = forest.predict(dataset["holdout_features"])
    print(scores(dataset["holdout_labels"], predictions, classes=(1, 3)))
```

| NPZ entries | Shape and meaning |
| --- | --- |
| `training_features` | `(10, 3094, 9)` in chronological season, location, feature order |
| `training_labels` | One historical EAD class per training location |
| `holdout_features`, `holdout_labels` | `(82, 9)` spectral inputs on the January–March 2026 composite and one EAD class per test location |
| `training_pixels`, `holdout_pixels` | Zero-based `(row, column)` pairs on the shared 60 m EPSG:32639 grid |
| `training_polygon_indices`, `holdout_polygon_indices` | Polygon indices assigned by the pipeline for split tracking |
| `feature_names`, `season_starts` | Feature-column names and the start dates of the ten seasons |

Class `1` is low and class `3` is high. The 82 holdout pixels come from seven polygons and include three high-class pixels. Repeated observations across seasons reuse the same mapped labels. The scores inside this release measure agreement with the historical EAD map. Field validation requires dated, georeferenced soil measurements.

## Dataset sources and attribution

- **Sentinel‑2.** Contains modified Copernicus Sentinel data [2017–2026]. Reflectance assets from Earth Search were masked, clipped to Liwa, aligned to a 60 m grid and combined into seasonal composites. [Copernicus Sentinel data licence](https://cds.climate.copernicus.eu/licences/ec-sentinel) · [Earth Search documentation](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md)
- **WorldCover.** © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. The 2021 v200 land-cover layer was clipped and resampled to the project grid. [Zanaga et al., ESA WorldCover 10 m 2021 v200](https://doi.org/10.5281/zenodo.7254221) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Soil salinity.** Environment Agency – Abu Dhabi, Abu Dhabi Soil Survey project, `SoilSalinity0_50cm`. EAD identifies map scale and site inspection as considerations for land-use decisions. [AD-SDI source layer](https://arcgis.sdi.abudhabi.ae/agspublish/rest/services/OpenData/ADSDI_OpenData/MapServer/181) · [Layer metadata](https://arcgis.sdi.abudhabi.ae/agspublish/rest/services/OpenData/ADSDI_OpenData/MapServer/181/metadata)
