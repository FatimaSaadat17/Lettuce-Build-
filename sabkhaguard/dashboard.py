"""Prepare the local Liwa dashboard using the existing Step 1 outputs."""

import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling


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


def prepare():
    audit_dir = ROOT / "outputs" / "coverage-2026-02"
    audit = read_report(audit_dir / "label_coverage.json")
    destination = PAGE / "generated"
    destination.mkdir(exist_ok=True)
    multiyear_paths = [ROOT / "outputs" / folder / "multiyear_comparison.json"
                       for folder in ("2026-ten-year", "2026-expanded")]
    expanded_path = next((path for path in multiyear_paths if path.is_file()), None)
    training = None
    if expanded_path is not None:
        from .dashboard_plots import save_plots

        model_dir = expanded_path.parent
        comparison = read_report(expanded_path)
        seasons = comparison["imagery"]
        training = {"locations": comparison["training_locations"], "observations": comparison["training_observations"],
                    "seasons": len(seasons), "first_year": seasons[0]["start"][:4],
                    "last_year": seasons[-1]["start"][:4],
                    "scenes": sum(season.get("scene_count") or 0 for season in seasons)}
        save_plots(comparison, destination)
    else:
        model_dir = ROOT / "outputs" / "2026"
        comparison = read_report(model_dir / "step1_ead_experiment_comparison.json")
    sources = {"coverage": audit_dir / "label_coverage.tif",
               **{key: model_dir / model["map"] for key, model in comparison["models"].items()}}
    with rasterio.open(ROOT / audit["imagery"]) as basemap:
        render_basemap(basemap, destination / "satellite.jpg")
        layers = {key: render_layer(source, destination / f"{key}.png", basemap)
                  for key, source in sources.items()}
        metadata = {"aspect": basemap.width / basemap.height,
                    "width_km": basemap.width * basemap.res[0] / 1000}
    data = {
        "coverage": audit["coverage"], "support": audit["label_support_by_class"],
        "source_scenes": audit["source_scenes"], "resolution": audit["pixel_size_metres"][0],
        "start": audit["imagery_start"], "soil_source": audit["soil_source"],
        "comparison": comparison["models"], "selected": comparison["selected_model"],
        "training": training,
        "holdout_pixels": sum(comparison["pixel_counts"]["holdout"].values()),
        "holdout_polygons": comparison["entity_counts"]["holdout"],
        "map": metadata, "layers": layers,
    }
    verification_dir = ROOT / "outputs" / "step2-groundwater"
    if (verification_dir / "plot_verification.csv").is_file():
        data["verification"] = read_report(verification_dir / "screening_summary.json").get("verification")
    (destination / "data.js").write_text(f"window.liwaDashboard = {json.dumps(data)};\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        prepare()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not prepare dashboard assets. {error}") from error
    print(f"Open {(PAGE / 'index.html').as_uri()}")
