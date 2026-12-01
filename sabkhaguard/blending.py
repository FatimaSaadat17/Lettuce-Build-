"""Estimate freshwater volumes for Liwa plots with documented field evidence."""

import argparse
import csv
import json
import math
from collections import Counter
from datetime import date
from pathlib import Path

from shapely.geometry import Point, shape

from .datasets import write_json


STEP2 = Path("outputs/step2-groundwater")
OUTPUT = Path("outputs/step3-blending")
INPUT_FIELDS = ("plot_id", "target_ecw_ds_m", "irrigation_l_per_day", "awg_ecw_ds_m",
                "target_reference", "demand_reference", "awg_test_reference")
SOURCE_FIELDS = ("water_source", "source_confirmed_on", "source_record_reference")
WELL_FIELDS = ("well_id", "sampled_on", "tds_mg_l", "well_ecw_ds_m", "well_sampling_point", "well_test_reference")
SOIL_FIELDS = ("soil_sample_id", "soil_sampled_on", "soil_longitude", "soil_latitude", "soil_depth_top_cm",
               "soil_depth_bottom_cm", "soil_ece_ds_m", "soil_test_reference")
RESULT_FIELDS = ("data_status", "plot_id", "status", "groundwater_ecw_ds_m", "target_ecw_ds_m", "awg_ecw_ds_m",
                 "irrigation_l_per_day", "freshwater_share_pct", "freshwater_to_groundwater_ratio",
                 "freshwater_l_per_day", "groundwater_l_per_day")


def read_by_plot(path, columns):
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} is missing required columns: {', '.join(columns)}.")
        for line, row in enumerate(reader, 2):
            values = {key: (row[key] or "").strip() for key in columns}
            plot_id = values["plot_id"]
            if not plot_id or plot_id in rows:
                raise ValueError(f"Missing or duplicate plot ID on line {line} of {path}.")
            rows[plot_id] = values
    return rows


def number(value, minimum=0):
    try:
        result = float(value)
    except ValueError as error:
        raise ValueError(f"Expected a number, received {value!r}.") from error
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"Expected a finite number at or above {minimum}.")
    return result


def check_date(value, since):
    observed_on = date.fromisoformat(value)
    if observed_on > date.today():
        raise ValueError("Field evidence date is in the future.")
    return since is None or observed_on >= since


def evidence_status(row, parcel, since):
    if not all(row.get(key) for key in SOURCE_FIELDS) or row["water_source"] == "unknown":
        return "irrigation_source_pending"
    if row["water_source"] not in {"groundwater", "other"}:
        raise ValueError("Water source must be groundwater, other, or unknown.")
    if not check_date(row["source_confirmed_on"], since):
        return "irrigation_source_update_needed"
    if row["water_source"] == "other":
        return "other_irrigation_source"
    if not all(row.get(key) for key in WELL_FIELDS):
        return "well_test_pending"
    if not check_date(row["sampled_on"], since):
        return "well_test_update_needed"
    number(row["tds_mg_l"])
    number(row["well_ecw_ds_m"])
    if not all(row.get(key) for key in SOIL_FIELDS):
        return "soil_sample_pending"
    if not check_date(row["soil_sampled_on"], since):
        return "soil_sample_update_needed"
    if not parcel.covers(Point(float(row["soil_longitude"]), float(row["soil_latitude"]))):
        raise ValueError("Soil sample coordinates fall outside the plot.")
    if number(row["soil_depth_bottom_cm"]) <= number(row["soil_depth_top_cm"]):
        raise ValueError("Soil sample depth interval is invalid.")
    number(row["soil_ece_ds_m"])
    return "field_records_present"


def freshwater_share(groundwater, freshwater, target):
    if groundwater <= target:
        return 0.0
    if freshwater > target:
        return None
    return (groundwater - target) / (groundwater - freshwater)


def estimate(plot_id, field, params, parcel, since, data_status):
    status = evidence_status(field, parcel, since)
    result = {"data_status": data_status, "plot_id": plot_id, "status": status}
    if status != "field_records_present":
        return result
    if not all(params.get(key) for key in INPUT_FIELDS[1:]):
        result["status"] = "blending_inputs_pending"
        return result
    demand = number(params["irrigation_l_per_day"])
    if demand == 0:
        raise ValueError("Daily irrigation demand must be positive.")
    groundwater = number(field["well_ecw_ds_m"])
    freshwater = number(params["awg_ecw_ds_m"])
    target = number(params["target_ecw_ds_m"])
    result.update(groundwater_ecw_ds_m=groundwater, target_ecw_ds_m=target, awg_ecw_ds_m=freshwater,
                  irrigation_l_per_day=demand)
    share = freshwater_share(groundwater, freshwater, target)
    if share is None:
        result["status"] = "target_unreachable"
    else:
        percent = round(100 * share, 2)
        result.update(status="estimate_available", freshwater_share_pct=percent,
                      freshwater_to_groundwater_ratio=f"{percent:g}:{100 - percent:g}",
                      freshwater_l_per_day=round(demand * share, 2),
                      groundwater_l_per_day=round(demand * (1 - share), 2))
    return result


def assess(args):
    roster = read_by_plot(args.step2 / "plot_verification.csv", ("plot_id",))
    fields = read_by_plot(args.verification, ("plot_id", *SOURCE_FIELDS, *WELL_FIELDS, *SOIL_FIELDS))
    inputs = read_by_plot(args.inputs, INPUT_FIELDS) if args.inputs is not None else {}
    unmatched = inputs.keys() - roster.keys()
    if unmatched:
        raise ValueError(f"Blending input plot IDs must appear in the Step 2 worksheet: {', '.join(sorted(unmatched))}.")
    features = json.loads((args.step2 / "all_plots.geojson").read_text())["features"]
    parcels = {item["properties"]["plot_id"]: shape(item["geometry"]) for item in features
               if item["properties"]["plot_id"] in roster}
    results = []
    for plot_id in roster:
        try:
            results.append(estimate(plot_id, fields.get(plot_id, {}), inputs.get(plot_id, {}),
                                    parcels[plot_id], args.sampled_since, args.data_status))
        except ValueError as error:
            raise ValueError(f"Plot {plot_id}: {error}") from error
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "blending_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(results)
    counts = Counter(row["status"] for row in results)
    field_records_complete = sum(counts[status] for status in
                                 ("blending_inputs_pending", "target_unreachable", "estimate_available"))
    write_json(args.output / "summary.json", {"data_status": args.data_status, "plots": len(results),
                                              "estimates": counts["estimate_available"],
                                              "field_records_complete": field_records_complete,
                                              "status_counts": dict(counts)})
    print(f"Computed {counts['estimate_available']} estimates for {len(results)} plots.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step2", type=Path, default=STEP2)
    parser.add_argument("--verification", type=Path, help="Working copy of the Step 2 field worksheet")
    parser.add_argument("--inputs", type=Path, help="CSV using data/blending-input-template.csv")
    parser.add_argument("--sampled-since", type=date.fromisoformat, help="Earliest acceptable evidence date")
    parser.add_argument("--data-status", choices=("real", "mock"), default="real",
                        help="Label every result as real evidence or mock prototype data")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.verification = args.verification or args.step2 / "plot_verification.csv"
    try:
        assess(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
