"""Prepare the local Liwa dashboard from the available screening results."""

import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling

from .baseline import agriculture_mask, predictor_cube


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "dashboard"
COLORS = {
    1: (48, 215, 161, 245), 2: (255, 195, 72, 242), 3: (254, 91, 96, 255),
    4: (202, 212, 205, 230), 5: (172, 116, 230, 240), 6: (94, 173, 251, 240),
}


def read_report(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render_basemap(src, path):
    width = min(src.width, 1600)
    height = round(src.height * width / src.width)
    rgb = src.read([3, 2, 1], out_shape=(3, height, width), masked=True, resampling=Resampling.average)
    available = ~np.ma.getmaskarray(rgb).any(axis=0)
    stretched = np.clip((rgb.filled(0) - 0.035) / 0.44, 0, 1) ** 0.88
    colors = (stretched.transpose(1, 2, 0) * 255).astype(np.uint8)
    colors[~available] = (45, 57, 54)
    Image.fromarray(colors).save(path, quality=88, optimize=True)


def render_layer(path, destination, basemap):
    with rasterio.open(path) as layer:
        if (layer.shape, layer.transform, layer.crs) != (basemap.shape, basemap.transform, basemap.crs):
            raise ValueError(f"{path.name} does not align with the February basemap grid.")
        codes = layer.read(1)
    lookup = np.zeros((256, 4), dtype=np.uint8)
    for code, color in COLORS.items():
        lookup[code] = color
    Image.fromarray(lookup[codes]).save(destination, optimize=True)
    return {str(code): int(np.count_nonzero(codes == code)) for code in COLORS}


def render_ndvi(path, destination, basemap):
    with rasterio.open(path) as src:
        if (src.shape, src.transform, src.crs) != (basemap.shape, basemap.transform, basemap.crs):
            return False
        features, landcover = predictor_cube(src)
        ndvi = features[-3]
    valid = agriculture_mask(basemap, landcover, None) & np.isfinite(ndvi)
    colors = np.zeros((*ndvi.shape, 4), dtype=np.uint8)
    for channel, stops in enumerate(zip((142, 83, 40), (243, 214, 125), (26, 128, 77))):
        colors[..., channel][valid] = np.interp(ndvi[valid], (-1, 0, 1), stops)
    colors[..., 3][valid] = 255
    Image.fromarray(colors).save(destination, optimize=True)
    return True


def climate_summary(path):
    report = read_report(path)
    months = report["monthly"]
    temperatures = [month["mean_temperature_c"] for month in months]
    humidity = [month["mean_relative_humidity_pct"] for month in months]
    return {"first_year": report["years"][0], "last_year": report["years"][-1],
            "min_temperature": min(temperatures), "max_temperature": max(temperatures),
            "min_humidity": min(humidity), "max_humidity": max(humidity)}


def blending_summary(folder):
    summary = read_report(folder / "summary.json")
    with (folder / "blending_results.csv").open(newline="", encoding="utf-8-sig") as handle:
        estimates = [row for row in csv.DictReader(handle) if row["status"] == "estimate_available"]
    if estimates:
        shares = [float(row["freshwater_share_pct"]) for row in estimates]
        freshwater = [float(row["freshwater_l_per_day"]) for row in estimates]
        groundwater = [float(row["groundwater_l_per_day"]) for row in estimates]
        well_ecw = [float(row["groundwater_ecw_ds_m"]) for row in estimates]
        targets = [float(row["target_ecw_ds_m"]) for row in estimates]
        awg_ecw = [float(row["awg_ecw_ds_m"]) for row in estimates]
        demand = [float(row["irrigation_l_per_day"]) for row in estimates]
        summary.update({
            "freshwater_share_min_pct": min(shares), "freshwater_share_max_pct": max(shares),
            "freshwater_l_per_day_total": round(sum(freshwater), 2),
            "groundwater_l_per_day_total": round(sum(groundwater), 2),
            "groundwater_ecw_min_ds_m": min(well_ecw), "groundwater_ecw_max_ds_m": max(well_ecw),
            "target_ecw_min_ds_m": min(targets), "target_ecw_max_ds_m": max(targets),
            "awg_ecw_min_ds_m": min(awg_ecw), "awg_ecw_max_ds_m": max(awg_ecw),
            "irrigation_l_per_day_min": min(demand), "irrigation_l_per_day_max": max(demand),
        })
    return summary


def prepare():
    audit_dir = ROOT / "outputs" / "coverage-2026-02"
    audit = read_report(audit_dir / "label_coverage.json")
    destination = PAGE / "generated"
    destination.mkdir(exist_ok=True)
    multiyear_paths = [ROOT / "outputs" / folder / "multiyear_comparison.json"
                       for folder in ("2026-ten-year", "2026-expanded")]
    expanded_path = next((path for path in multiyear_paths if path.is_file()), None)
    training = None
    recent_year = audit["imagery_start"][:4]
    scene_paths = [audit["imagery"]]
    imagery_years = [recent_year]
    if expanded_path is not None:
        from .dashboard_plots import save_plots

        model_dir = expanded_path.parent
        comparison = read_report(expanded_path)
        seasons = comparison["imagery"]
        scene_paths = [item["path"] for item in seasons]
        imagery_years = [item["start"][:4] for item in seasons]
        recent_year = imagery_years[-1]
        training = {"locations": comparison["training_locations"], "observations": comparison["training_observations"],
                    "seasons": len(seasons), "first_year": seasons[0]["start"][:4],
                    "last_year": seasons[-1]["start"][:4],
                    "scenes": sum(season.get("scene_count") or 0 for season in seasons)}
        save_plots(comparison, destination)
    else:
        model_dir = ROOT / "outputs" / "2026"
        comparison = read_report(model_dir / "step1_ead_experiment_comparison.json")
    sources = {"coverage": audit_dir / "label_coverage.tif",
               "unet": model_dir / comparison["models"]["unet"]["map"]}
    imagery_source = "the archived satellite dataset"
    if all("liwa-stac-" in path for path in scene_paths):
        imagery_source = "Earth Search"
    if all("liwa-gee-" in path for path in scene_paths):
        imagery_source = "Google Earth Engine"
    latest_stack = ROOT / scene_paths[-1] if expanded_path is not None else ROOT / "data" / "raw" / f"liwa-stac-{recent_year}.tif"
    ndvi_year = None
    with rasterio.open(ROOT / audit["imagery"]) as basemap:
        render_basemap(basemap, destination / "satellite.jpg")
        layers = {key: render_layer(source, destination / f"{key}.png", basemap)
                  for key, source in sources.items()}
        if latest_stack.is_file() and render_ndvi(latest_stack, destination / "ndvi.png", basemap):
            ndvi_year = recent_year
        metadata = {"aspect": basemap.width / basemap.height,
                    "width_km": basemap.width * basemap.res[0] / 1000}
    data = {
        "coverage": audit["coverage"], "support": audit["label_support_by_class"],
        "source_scenes": audit["source_scenes"], "resolution": audit["pixel_size_metres"][0],
        "start": audit["imagery_start"], "soil_source": audit["soil_source"],
        "imagery_years": imagery_years, "imagery_source": imagery_source, "ndvi_year": ndvi_year,
        "training": training,
        "holdout_pixels": sum(comparison["pixel_counts"]["holdout"].values()),
        "map": metadata, "layers": layers,
    }
    verification_dir = ROOT / "outputs" / "step2-groundwater"
    verification_report = verification_dir / "screening_summary.json"
    if verification_report.is_file() and (verification_dir / "plot_verification.csv").is_file():
        data["verification"] = read_report(verification_report).get("verification")
    blending_dir = ROOT / "outputs" / "step3-blending"
    if (blending_dir / "summary.json").is_file() and (blending_dir / "blending_results.csv").is_file():
        data["blending"] = blending_summary(blending_dir)
    mock_dir = ROOT / "outputs" / "step3-mock"
    if (mock_dir / "summary.json").is_file() and (mock_dir / "blending_results.csv").is_file():
        data["mock"] = blending_summary(mock_dir)
    climate_report = ROOT / "data" / "raw" / "liwa-era5-land" / "summary.json"
    if climate_report.is_file():
        data["climate"] = climate_summary(climate_report)
    (destination / "data.js").write_text(f"window.liwaDashboard = {json.dumps(data)};\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        prepare()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not prepare dashboard assets. {error}") from error
    print(f"Open {(PAGE / 'index.html').as_uri()}")
