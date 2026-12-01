"""Create clearly labeled mock field and blending inputs for the 25-plot prototype."""

import argparse
import csv
from pathlib import Path


SOURCE = Path("outputs/step2-groundwater/plot_verification.csv")
OUTPUT = Path("data/mock")
MOCK_REFERENCE = "MOCK-PROTOTYPE-ONLY"


def mapped_tds(band, index):
    lower, raw_upper = band.split("–<")
    upper = int(raw_upper)
    minimum = int(lower)
    return min(upper - 100, minimum + 800 + 175 * index)


def generate(source, output):
    with source.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = list(rows[0]) if rows else []
    if len(rows) != 25:
        raise ValueError(f"Expected 25 shortlisted plots, found {len(rows)}.")

    output.mkdir(parents=True, exist_ok=True)
    verification = output / "plot_verification_mock.csv"
    with verification.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows, 1):
            tds = mapped_tds(row["overlap_groundwater_bands_mg_l"], index)
            row.update({
                "water_source": "groundwater",
                "source_confirmed_on": "2026-09-01",
                "source_record_reference": MOCK_REFERENCE,
                "well_id": f"MOCK-WELL-{index:03d}",
                "sampled_on": "2026-09-02",
                "tds_mg_l": tds,
                "well_ecw_ds_m": round(tds / 640, 2),
                "well_sampling_point": "Supplying-well outlet (mock)",
                "well_test_reference": MOCK_REFERENCE,
                "soil_sample_id": f"MOCK-SOIL-{index:03d}",
                "soil_sampled_on": "2026-09-03",
                "soil_longitude": row["longitude"],
                "soil_latitude": row["latitude"],
                "soil_depth_top_cm": 0,
                "soil_depth_bottom_cm": 50,
                "soil_ece_ds_m": 16 + index % 8 * 1.75,
                "soil_test_reference": MOCK_REFERENCE,
                "notes": "Synthetic demonstration record. No field measurement or farm confirmation.",
            })
            writer.writerow(row)

    blending = output / "blending_inputs_mock.csv"
    fields = ("plot_id", "target_ecw_ds_m", "irrigation_l_per_day", "awg_ecw_ds_m",
              "target_reference", "demand_reference", "awg_test_reference")
    with blending.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows, 1):
            writer.writerow({
                "plot_id": row["plot_id"],
                "target_ecw_ds_m": 4,
                "irrigation_l_per_day": 12_000 + index * 500,
                "awg_ecw_ds_m": 0.1,
                "target_reference": MOCK_REFERENCE,
                "demand_reference": MOCK_REFERENCE,
                "awg_test_reference": MOCK_REFERENCE,
            })
    print(f"Created {len(rows)} clearly labeled mock plot records in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        generate(args.source, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
