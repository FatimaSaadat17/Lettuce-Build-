"""Screen Liwa agricultural plots for overlapping soil and groundwater salinity."""

import argparse
import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import WindowError
from rasterio.features import geometry_mask, geometry_window, rasterize
from rasterio.warp import transform, transform_geom
from shapely import STRtree
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from .baseline import polygons, write_raster
from .datasets import CRS, LIWA, download_arcgis_layer, write_json


GROUNDWATER_LAYER = "https://edp.ead.ae/server/rest/services/Enviroportal/Groundwater/MapServer/2"
PLOT_LAYER = "https://arcgis.sdi.abudhabi.ae/agspublish/rest/services/Pub/Generic_Search/MapServer/10"
WELL_LAYER = "https://edp.ead.ae/server/rest/services/Enviroportal/Groundwater/MapServer/0"
GROUNDWATER_FILE = Path("data/raw/ead-liwa-groundwater-2017.geojson")
PLOT_FILE = Path("data/raw/adsdi-liwa-agricultural-plots.geojson")
WELL_FILE = Path("data/raw/ead-liwa-monitoring-wells.geojson")
SOIL_MAP = Path("outputs/2026-ten-year/unet_pooled.tif")
OUTPUT = Path("outputs/step2-groundwater")
MEASURED_TDS_THRESHOLD = 2000
MAPPED_TDS_MINIMUM = 4000
# EAD uses the RuleID legend, including the highest bin with an open upper bound here.
TDS_BANDS = {1: (0, 500), 2: (500, 1000), 3: (1000, 1500), 4: (1500, 4000),
             5: (4000, 7000), 6: (7000, 10000), 7: (10000, 25000), 8: (25000, None)}
UNKNOWN_WATER = 255
SCREEN_CODES = {0: "Soil prediction unavailable", 1: "Soil below high class", 2: "Soil high, water below 1500 mg/L",
                3: "Soil high, water band spans 2000 mg/L", 4: "Soil high, water at least 4000 mg/L",
                5: "Soil high, groundwater class unavailable or ambiguous"}
WATER_COLORS = {1: (0, 77, 168, 255), 2: (0, 112, 255, 255), 3: (102, 134, 185, 255),
                4: (115, 178, 255, 255), 5: (190, 232, 255, 255), 6: (205, 228, 144, 255),
                7: (217, 199, 86, 255), 8: (213, 65, 70, 255)}
SCREEN_COLORS = {1: (148, 167, 158, 255), 2: (69, 117, 180, 255), 3: (244, 170, 63, 255),
                 4: (193, 48, 59, 255), 5: (117, 86, 151, 255)}
IRRIGATION_COLUMNS = ("plot_id", "water_source", "well_id", "sampled_on", "tds_mg_l")
CSV_FIELDS = ("rank", "plot_id", "plot_number", "community", "district", "screening_status", "longitude",
              "latitude", "coordinate_basis", "valid_soil_pixels", "low_soil_pixels", "moderate_soil_pixels",
              "high_soil_pixels", "overlap_pixels", "overlap_area_ha", "overlap_pct_of_modeled_plot",
              "overlap_groundwater_bands_mg_l", "parcel_groundwater_bands_mg_l", "groundwater_map_coverage_pct",
              "public_monitoring_wells_on_plot", "nearest_public_monitoring_well", "nearest_public_monitoring_well_m",
              "irrigation_water_source", "well_id", "sampled_on", "measured_tds_mg_l", "soil_field_verification")
CANDIDATE_STATUSES = {"reported_saline_groundwater", "groundwater_sample_needed", "verify_irrigation_source"}
VERIFICATION_CONTEXT = ("plot_id", "plot_number", "community", "district", "longitude", "latitude",
                        "overlap_pixels", "overlap_groundwater_bands_mg_l")
VERIFICATION_EVIDENCE = (
    "water_source", "source_confirmed_on", "source_record_reference", "well_id", "sampled_on",
    "tds_mg_l", "well_ecw_ds_m", "well_sampling_point", "well_test_reference", "soil_sample_id", "soil_sampled_on",
    "soil_longitude", "soil_latitude", "soil_depth_top_cm", "soil_depth_bottom_cm",
    "soil_ece_ds_m", "soil_test_reference", "notes",
)


def fetch(args):
    download_arcgis_layer(GROUNDWATER_LAYER, args.groundwater, "OBJECTID,Classes,Value_Max,RuleID")
    download_arcgis_layer(PLOT_LAYER, args.plots,
                          "OBJECTID,PLOTID,PLOTNUMBER,COMMUNITYENG,DISTRICTENG,PRIMARYUSEENG",
                          where="PRIMARYUSEENG=0")
    download_arcgis_layer(WELL_LAYER, args.wells, "OBJECTID,WellName")


def raster_groundwater(src, path):
    by_rule = {code: [] for code in TDS_BANDS}
    for geometry, props in polygons(path, src.crs):
        rule = props["RuleID"]
        if rule not in TDS_BANDS or props["Classes"] != rule - 1:
            raise ValueError(f"Unrecognized EAD groundwater rule {rule}.")
        _, upper = TDS_BANDS[rule]
        if upper is not None and props["Value_Max"] != upper:
            raise ValueError(f"Unexpected EAD groundwater class maximum for rule {rule}.")
        by_rule[rule].append(geometry)

    footprint = transform_geom("EPSG:4326", src.crs, mapping(box(*LIWA).segmentize(0.01)))
    inside = geometry_mask([footprint], src.shape, src.transform, invert=True)
    classes = np.zeros(src.shape, dtype="uint8")
    for rule, geometries in by_rule.items():
        if not geometries:
            continue
        inside_rule = inside & rasterize(geometries, out_shape=src.shape, transform=src.transform).astype(bool)
        conflict = inside_rule & (classes != 0)
        classes[inside_rule] = rule
        classes[conflict] = UNKNOWN_WATER
    footprint_shape = shape(footprint)
    regions = [(rule, shape(geom).intersection(footprint_shape))
               for rule, geometries in by_rule.items() for geom in geometries]
    return classes, regions


def read_irrigation(path):
    records = {}
    if path is None:
        return records
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not set(IRRIGATION_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError("The irrigation CSV must use the columns in data/plot-irrigation-template.csv.")
        for line, row in enumerate(reader, 2):
            if any(row[column] is None for column in IRRIGATION_COLUMNS):
                raise ValueError(f"Incomplete irrigation CSV row {line}.")
            plot_id, source, well, sampled_on, raw_tds = (row[key].strip() for key in IRRIGATION_COLUMNS)
            if not plot_id or plot_id in records or source not in {"groundwater", "other", "unknown"}:
                raise ValueError(f"Invalid or repeated plot ID or water source in irrigation CSV row {line}.")
            tds = float(raw_tds) if raw_tds else None
            if sampled_on:
                date.fromisoformat(sampled_on)
            if tds is not None and (not np.isfinite(tds) or tds < 0 or not sampled_on or not well or source != "groundwater"):
                raise ValueError(f"A TDS reading needs a groundwater source, well ID and date in row {line}.")
            records[plot_id] = (source, well, sampled_on, tds)
    return records


def read_monitoring_wells(path, crs):
    features = json.loads(path.read_text())["features"]
    wells = []
    for feature in features:
        geom = feature["geometry"]
        if not geom or geom["type"] != "Point":
            continue
        props = feature["properties"]
        wells.append((props.get("WellName") or str(props["OBJECTID"]),
                      shape(transform_geom("EPSG:4326", crs, geom))))
    return wells


def tds_bands_text(codes):
    return "; ".join(f"{TDS_BANDS[code][0]}–<{TDS_BANDS[code][1]}" if TDS_BANDS[code][1] else
                     f"{TDS_BANDS[code][0]}+" for code in sorted(set(codes)))


def screening_status(soil_counts, joint, spans_threshold, water_unavailable, source, tds):
    if not sum(soil_counts):
        return "no_modeled_soil"
    if not soil_counts[2]:
        return "no_high_modeled_soil"
    if source == "other":
        return "reported_non_groundwater"
    if tds is not None:
        return "reported_saline_groundwater" if tds > MEASURED_TDS_THRESHOLD else "measured_below_screening_threshold"
    if joint:
        return "groundwater_sample_needed" if source == "groundwater" else "verify_irrigation_source"
    if spans_threshold:
        return "groundwater_band_spans_threshold"
    if water_unavailable:
        return "groundwater_class_unavailable"
    return "high_soil_below_mapped_water_screen"


def plot_assessments(src, soil, water, overlay, plot_file, irrigation, regions, wells):
    plot_geometries = {}
    for geom, props in polygons(plot_file, src.crs):
        plot_id = str(props.get("PLOTID") or "").strip()
        if plot_id:
            plot_geometries.setdefault(plot_id, (props, []))[1].append(geom)

    counters = Counter(plots_with_geometry=len(plot_geometries), plots_with_modeled_soil=0,
                       plots_with_high_soil=0, plots_with_mapped_overlap=0)
    all_plots = []
    pixel_area = abs(src.transform.determinant) / 10_000
    groundwater_index = STRtree([geom for _, geom in regions])
    well_index = STRtree([point for _, point in wells]) if wells is not None else None
    for plot_id, (props, parts) in plot_geometries.items():
        geometry = parts[0] if len(parts) == 1 else mapping(unary_union([shape(part) for part in parts]))
        parcel = shape(geometry)
        ground_matches = [(regions[i][0], parcel.intersection(regions[i][1]))
                          for i in groundwater_index.query(parcel)]
        ground_matches = [(rule, part) for rule, part in ground_matches if part.area > 0]
        ground_area = unary_union([part for _, part in ground_matches]).area if ground_matches else 0
        wells_inside = len(well_index.query(parcel, predicate="covers")) if well_index is not None else None
        if wells:
            nearest_name, nearest_point = wells[well_index.nearest(parcel)]
            nearest_m = round(parcel.distance(nearest_point), 1)
        else:
            nearest_name, nearest_m = None, None

        try:
            window = geometry_window(src, [geometry])
        except WindowError:
            window = None
        soil_counts = [0, 0, 0]
        joint_count = spans_threshold = water_missing = 0
        selected_rules = []
        coordinate_basis = "parcel_interior_point"
        point = parcel.representative_point()
        x, y = point.x, point.y
        if window is not None:
            rows, cols = window.toslices()
            inside = geometry_mask([geometry], soil[rows, cols].shape, src.window_transform(window), invert=True)
            soil_window = soil[rows, cols]
            overlay_window = overlay[rows, cols]
            soil_counts = [int((inside & (soil_window == code)).sum()) for code in (1, 2, 3)]
            high = inside & (soil_window == 3)
            joint = inside & (overlay_window == 4)
            joint_count = int(joint.sum())
            spans_threshold = int((inside & (overlay_window == 3)).sum())
            water_missing = int((inside & (overlay_window == 5)).sum())
            selected_rules = np.unique(water[rows, cols][joint]).tolist()
            if soil_counts[2]:
                selected = joint if joint_count else high
                ys, xs = np.nonzero(selected)
                local_classes = water[rows, cols][selected]
                anchor = int(np.argmax(np.where(local_classes == UNKNOWN_WATER, 0, local_classes)))
                x, y = src.xy(int(window.row_off) + ys[anchor], int(window.col_off) + xs[anchor])
                coordinate_basis = "overlap_cell_center" if joint_count else "high_soil_cell_center"
        valid_count = sum(soil_counts)
        counters["plots_with_modeled_soil"] += bool(valid_count)
        counters["plots_with_high_soil"] += bool(soil_counts[2])
        counters["plots_with_mapped_overlap"] += bool(joint_count)
        source, well, sampled_on, tds = irrigation.get(plot_id, ("unknown", "", "", None))
        status = screening_status(soil_counts, joint_count, spans_threshold, water_missing, source, tds)
        longitude, latitude = transform(src.crs, "EPSG:4326", [x], [y])
        details = {
            "plot_id": plot_id, "plot_number": props.get("PLOTNUMBER"), "community": props.get("COMMUNITYENG"),
            "district": props.get("DISTRICTENG"), "screening_status": status,
            "longitude": round(longitude[0], 6), "latitude": round(latitude[0], 6), "coordinate_basis": coordinate_basis,
            "valid_soil_pixels": valid_count, "low_soil_pixels": soil_counts[0], "moderate_soil_pixels": soil_counts[1],
            "high_soil_pixels": soil_counts[2], "overlap_pixels": joint_count,
            "overlap_area_ha": round(joint_count * pixel_area, 3),
            "overlap_pct_of_modeled_plot": round(100 * joint_count / valid_count, 2) if valid_count else None,
            "overlap_groundwater_bands_mg_l": tds_bands_text(selected_rules),
            "parcel_groundwater_bands_mg_l": tds_bands_text(rule for rule, _ in ground_matches),
            "groundwater_map_coverage_pct": round(min(100, 100 * ground_area / parcel.area), 2),
            "public_monitoring_wells_on_plot": wells_inside,
            "nearest_public_monitoring_well": nearest_name, "nearest_public_monitoring_well_m": nearest_m,
            "irrigation_water_source": source, "well_id": well, "sampled_on": sampled_on, "measured_tds_mg_l": tds,
            "soil_field_verification": "unverified",
        }
        all_plots.append((details, geometry))

    candidates = [item for item in all_plots if item[0]["screening_status"] in CANDIDATE_STATUSES]
    candidates.sort(key=lambda item: (item[0]["screening_status"] != "reported_saline_groundwater",
                                      -item[0]["overlap_pixels"], -item[0]["overlap_pct_of_modeled_plot"],
                                      item[0]["plot_id"]))
    for rank, (row, _) in enumerate(candidates, 1):
        row["rank"] = rank
    return all_plots, candidates, counters


def write_plot_outputs(output, name, rows, crs):
    with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        csv_writer.writeheader()
        csv_writer.writerows(row for row, _ in rows)
    features = [{"type": "Feature", "geometry": transform_geom(crs, "EPSG:4326", geom), "properties": row}
                for row, geom in rows]
    write_json(output / f"{name}.geojson", {"type": "FeatureCollection", "features": features})


def prepare_verification_worksheet(path, plot_rows, irrigation_records):
    # Keep the original map matches in the worklist even when records change the shortlist.
    matches = sorted((row for row in plot_rows if row["overlap_pixels"]),
                     key=lambda row: (-row["overlap_pixels"], -row["overlap_pct_of_modeled_plot"], row["plot_id"]))
    if irrigation_records is None or irrigation_records.resolve() != path.resolve():
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("field_order", *VERIFICATION_CONTEXT, *VERIFICATION_EVIDENCE))
            writer.writeheader()
            for position, row in enumerate(matches, 1):
                writer.writerow({
                    "field_order": position, **{key: row[key] for key in VERIFICATION_CONTEXT},
                    "water_source": row["irrigation_water_source"], "well_id": row["well_id"],
                    "sampled_on": row["sampled_on"], "tds_mg_l": row["measured_tds_mg_l"],
                })
    return {
        "plots": len(matches),
        "source_records": sum(row["irrigation_water_source"] != "unknown" for row in matches),
        "well_readings": sum(row["measured_tds_mg_l"] is not None for row in matches),
    }


def render_preview(path, src, water, overlay, candidates):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    chart = Figure(figsize=(12.5, 6.6), layout="constrained", facecolor="#fbfcfa")
    FigureCanvasAgg(chart)
    axis = chart.add_subplot()
    axis.set_facecolor("#edf0ed")
    colors = [WATER_COLORS[code][:3] for code in TDS_BANDS]
    palette = ListedColormap(np.asarray(colors) / 255)
    left, bottom, right, top = src.bounds
    axis.imshow(np.ma.masked_where(~np.isin(water, tuple(TDS_BANDS)), water), cmap=palette,
                extent=(left / 1000, right / 1000, bottom / 1000, top / 1000),
                origin="upper", vmin=0.5, vmax=8.5, interpolation="nearest")

    for mask, color, border in ((overlay >= 2, "#ffffff", "#27332d"), (overlay == 4, "#be2c39", "#701b25")):
        rows, cols = np.nonzero(mask)
        x, y = rasterio.transform.xy(src.transform, rows, cols)
        axis.scatter(np.asarray(x) / 1000, np.asarray(y) / 1000, s=12, c=color, edgecolors=border, linewidths=0.35)
    if candidates:
        x, y = transform("EPSG:4326", src.crs, [row["longitude"] for row, _ in candidates],
                         [row["latitude"] for row, _ in candidates])
        axis.scatter(np.asarray(x) / 1000, np.asarray(y) / 1000, s=36, facecolors="none",
                     edgecolors="#242827", linewidths=0.75)
    axis.set(xlabel="UTM easting (km)", ylabel="UTM northing (km)")
    chart.suptitle("Liwa soil and groundwater salinity screen", x=0.04, ha="left", fontsize=18, fontweight="bold")
    axis.set_title("2017 EAD groundwater TDS and 2026 modeled soil salinity", loc="left", fontsize=11, color="#495950")
    handles = [Patch(facecolor=palette(i), label=f"{lo:,}–<{hi:,}" if hi else f"{lo:,}+")
               for i, (lo, hi) in enumerate(TDS_BANDS.values())]
    handles.extend((
        Patch(facecolor="#edf0ed", edgecolor="#b7c0b9", label="Groundwater unavailable"),
        Line2D([], [], color="#27332d", marker="o", markerfacecolor="white", linestyle="None", label="Modeled high soil"),
        Line2D([], [], color="#be2c39", marker="o", linestyle="None", label="High soil and ≥4,000 mg/L"),
        Line2D([], [], color="#242827", marker="o", markerfacecolor="none", linestyle="None", label="Shortlisted parcel"),
    ))
    axis.legend(handles=handles, title="Groundwater TDS (mg/L)", loc="center left",
                bbox_to_anchor=(1.015, 0.5), frameon=False, fontsize=9)
    chart.savefig(path, dpi=150, facecolor=chart.get_facecolor())


def screen(args):
    records = read_irrigation(args.irrigation_records)
    well_file = args.wells if args.wells is not None else (WELL_FILE if WELL_FILE.is_file() else None)
    args.output.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.soil_map) as src:
        if src.crs != CRS or src.count != 1:
            raise ValueError(f"Expected a single-band soil classification raster in {CRS}.")
        soil = src.read(1, masked=True).filled(0)
        if not np.isin(soil, (0, 1, 2, 3)).all():
            raise ValueError("Expected soil classes 1 (low), 2 (moderate) or 3 (high), with 0 for no data.")
        water, regions = raster_groundwater(src, args.groundwater)
        wells = read_monitoring_wells(well_file, src.crs) if well_file is not None else None
        overlay = np.zeros(src.shape, dtype="uint8")
        overlay[np.isin(soil, (1, 2))] = 1
        high = soil == 3
        known_water = np.isin(water, tuple(TDS_BANDS))
        mapped_priority = np.isin(water, [rule for rule, (lo, _) in TDS_BANDS.items() if lo >= MAPPED_TDS_MINIMUM])
        overlay[high & np.isin(water, (1, 2, 3))] = 2
        overlay[high & (water == 4)] = 3
        overlay[high & mapped_priority] = 4
        overlay[high & ~known_water] = 5
        all_plots, candidates, plot_counts = plot_assessments(
            src, soil, water, overlay, args.plots, records, regions, wells
        )
        candidate_area = (rasterize([geom for _, geom in candidates], out_shape=src.shape,
                                    transform=src.transform).astype(bool) if candidates else np.zeros(src.shape, dtype=bool))
        water_path = args.output / "groundwater_tds_classes.tif"
        write_raster(water_path, src, np.where(known_water, water, 0)[None], ("ead_tds_rule_id",), 0,
                     {"source": GROUNDWATER_LAYER, "units": "mg/L", "tds_bands": json.dumps(TDS_BANDS)},
                     colormap=WATER_COLORS)
        write_raster(args.output / "soil_groundwater_overlap.tif", src, overlay[None], ("screen_class",), 0,
                     {"codes": json.dumps(SCREEN_CODES), "water_source": GROUNDWATER_LAYER}, colormap=SCREEN_COLORS)
        render_preview(args.output / "overlap_preview.png", src, water, overlay, candidates)
        candidate_overlap = int(np.count_nonzero(candidate_area & (overlay == 4)))
        plot_rows = [row for row, _ in all_plots]
        candidate_rows = [row for row, _ in candidates]
        verification = prepare_verification_worksheet(
            args.output / "plot_verification.csv", plot_rows, args.irrigation_records
        )
        report = {
            "soil_map": str(args.soil_map), "groundwater": str(args.groundwater), "groundwater_source": GROUNDWATER_LAYER,
            "groundwater_survey_period": "2016–2017", "agricultural_plots": str(args.plots), "plot_source": PLOT_LAYER,
            "monitoring_wells": str(well_file) if well_file is not None else None,
            "monitoring_well_source": WELL_LAYER,
            "public_monitoring_wells_in_study_area": len(wells) if wells is not None else None,
            "plots_with_public_monitoring_wells": (
                sum(bool(row["public_monitoring_wells_on_plot"]) for row in plot_rows) if wells is not None else None
            ),
            "candidate_plots_with_public_monitoring_wells": (
                sum(bool(row["public_monitoring_wells_on_plot"]) for row in candidate_rows) if wells is not None else None
            ),
            "irrigation_records": str(args.irrigation_records) if args.irrigation_records else None,
            "mapped_tds_lower_bound_mg_l": MAPPED_TDS_MINIMUM, "measured_tds_screen_greater_than_mg_l": MEASURED_TDS_THRESHOLD,
            "tds_bands_mg_l": TDS_BANDS, "soil_prediction_pixels": int(np.count_nonzero(soil)),
            "soil_high_pixels": int(high.sum()), "overlay_pixel_counts": {name: int((overlay == code).sum())
                                                                           for code, name in SCREEN_CODES.items() if code},
            "overlap_area_ha": round(int((overlay == 4).sum()) * abs(src.transform.determinant) / 10_000, 3),
            "plot_counts": dict(plot_counts), "candidate_plots": len(candidates),
            "plots_with_groundwater_map_coverage": sum(bool(row["parcel_groundwater_bands_mg_l"]) for row in plot_rows),
            "all_plot_status_counts": dict(Counter(row["screening_status"] for row in plot_rows)),
            "verification": verification,
            "overlap_pixels_in_candidate_plots": candidate_overlap,
            "overlap_area_in_candidate_plots_ha": round(candidate_overlap * abs(src.transform.determinant) / 10_000, 3),
            "candidate_plots_by_community": dict(Counter(row["community"] or "Unspecified" for row, _ in candidates)),
            "candidate_status_counts": dict(Counter(row["screening_status"] for row, _ in candidates)),
            "interpretation": "Co-location uses historical groundwater classes and experimental modeled soil risk."
                              " Monitoring well locations show proximity only."
                              " Farm irrigation sources, current water chemistry and soil salinity require verification.",
        }
        write_plot_outputs(args.output, "all_plots", all_plots, src.crs)
        write_plot_outputs(args.output, "candidate_plots", candidates, src.crs)

    write_json(args.output / "screening_summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    download = commands.add_parser("fetch", help="Download EAD groundwater data, monitoring wells and agricultural plots")
    overlay = commands.add_parser("screen", help="Produce the groundwater overlay and assess agricultural plots")
    for command in (download, overlay):
        command.add_argument("--groundwater", type=Path, default=GROUNDWATER_FILE)
        command.add_argument("--plots", type=Path, default=PLOT_FILE)
    download.add_argument("--wells", type=Path, default=WELL_FILE)
    overlay.add_argument("--wells", type=Path, help=f"Monitoring wells GeoJSON (defaults to {WELL_FILE} if present)")
    overlay.add_argument("--soil-map", type=Path, default=SOIL_MAP)
    overlay.add_argument("--output", type=Path, default=OUTPUT)
    overlay.add_argument("--irrigation-records", type=Path, help="CSV of documented plot water sources and samples")
    args = parser.parse_args()
    try:
        (fetch if args.action == "fetch" else screen)(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
