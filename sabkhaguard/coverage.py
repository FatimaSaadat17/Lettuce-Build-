"""Check where EAD mapped salinity labels overlap usable Liwa farm imagery."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

from .baseline import (CLASS_NAMES, agriculture_mask, mapped_raster, predictor_cube,
                       raster_coordinates, spatial_groups, write_raster)
from .datasets import write_json


CODES = {0: "outside agriculture mask", **CLASS_NAMES, 4: "no mapped label",
         5: "overlapping labels", 6: "no usable imagery"}
COLORS = {0: (0, 0, 0, 0), 1: (26, 152, 80, 255), 2: (254, 224, 139, 255),
          3: (215, 48, 39, 255), 4: (130, 130, 130, 255), 5: (117, 59, 174, 255),
          6: (43, 131, 186, 255)}


def overlap_summary(area, observed, overlaps):
    total = int(area.sum())
    clear = int(np.count_nonzero(area & observed))
    labeled = int(np.count_nonzero(area & (overlaps == 1)))
    usable = int(np.count_nonzero(area & observed & (overlaps == 1)))
    return {
        "agricultural_pixels": total,
        "pixels_with_usable_imagery": clear,
        "pixels_with_one_mapped_label": labeled,
        "pixels_with_usable_imagery_and_one_label": usable,
        "pixels_with_overlapping_labels": int(np.count_nonzero(area & (overlaps > 1))),
        "label_coverage_pct_of_agricultural_pixels": 100 * labeled / total if total else None,
        "joint_coverage_pct_of_agricultural_pixels": 100 * usable / total if total else None,
    }


def audit(imagery, soil, output, farms):
    soil_data = json.loads(soil.read_text())
    properties = [feature.get("properties") or {} for feature in soil_data["features"]]
    with rasterio.open(imagery) as src:
        features, landcover = predictor_cube(src)
        agriculture = agriculture_mask(src, landcover, farms)
        if not agriculture.any():
            raise ValueError("The agriculture mask contains no pixels on this imagery grid.")
        observed = np.isfinite(features).all(axis=0)
        owner, overlaps, labels = mapped_raster(src, soil)
        usable = agriculture & observed & (overlaps == 1)
        lookup = np.zeros(len(labels) + 1, dtype=np.uint8)
        for polygon_id, code in labels.items():
            lookup[polygon_id] = code
        mapped_class = lookup[owner]

        overlay = np.zeros(src.shape, dtype=np.uint8)
        overlay[agriculture & observed & (overlaps == 0)] = 4
        overlay[agriculture & observed & (overlaps > 1)] = 5
        overlay[agriculture & ~observed] = 6
        overlay[usable] = mapped_class[usable]

        by_class = {}
        for code, name in CLASS_NAMES.items():
            rows, cols = np.nonzero(usable & (mapped_class == code))
            blocks, _ = spatial_groups(raster_coordinates(src, rows, cols))
            by_class[name] = {"usable_pixels": len(rows),
                              "polygons": len(np.unique(owner[rows, cols])),
                              "blocks_5km": len(blocks)}

        manifest_path = imagery.with_suffix(".json")
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        summary = overlap_summary(agriculture, observed, overlaps)
        pixel_hectares = abs(src.transform.determinant) / 10_000
        summary["agricultural_area_ha"] = summary["agricultural_pixels"] * pixel_hectares
        summary["area_with_usable_imagery_and_one_label_ha"] = (
            summary["pixels_with_usable_imagery_and_one_label"] * pixel_hectares
        )
        report = {
            "imagery": str(imagery), "soil_labels": str(soil), "soil_source": soil_data.get("source"),
            "imagery_start": src.tags().get("start") or manifest.get("start"),
            "imagery_end_exclusive": src.tags().get("end_exclusive") or manifest.get("end_exclusive"),
            "source_scenes": len(manifest["scenes"]) if "scenes" in manifest else None,
            "crs": str(src.crs), "pixel_size_metres": list(src.res),
            "agriculture_mask": str(farms) if farms else "ESA WorldCover cropland and tree cover",
            "coverage": summary, "label_support_by_class": by_class,
            "source_polygon_count": len(properties),
            "polygons_with_created_date": sum(row.get("CREATEDON") is not None for row in properties),
            "polygons_with_validation_date": sum(row.get("VALIDATEDON") is not None for row in properties),
            "temporal_alignment": "Unverified. Layer supplies historical classes without sample dates.",
            "overlay_codes": CODES,
        }
        if farms is None:
            report["coverage_by_land_cover"] = {
                "cropland": overlap_summary(landcover == 40, observed, overlaps),
                "tree_cover": overlap_summary(landcover == 10, observed, overlaps),
            }
        output.mkdir(parents=True, exist_ok=True)
        write_raster(output / "label_coverage.tif", src, overlay[None], ("label_coverage",), 0,
                     {"class_codes": json.dumps(CODES), "interpretation": "Availability of EAD mapped labels"},
                     colormap=COLORS)
    write_json(output / "label_coverage.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagery", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=Path("data/raw/ead-liwa-0-50cm.geojson"))
    parser.add_argument("--farm-mask", type=Path, help="WGS84 GeoJSON farm polygons")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        audit(args.imagery, args.labels, args.output, args.farm_mask)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
