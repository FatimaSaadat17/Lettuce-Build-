"""Download Liwa ERA5-Land temperature and humidity for the imagery seasons."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import requests

from .datasets import YEARS, get_json, season, write_json


ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OUTPUT = Path("data/raw/liwa-era5-land")
TIMEZONE = "Asia/Dubai"
LOCATIONS = (("West", 23.14, 53.69), ("Central", 23.12, 53.86), ("East", 23.07, 54.04))
VARIABLES = ("temperature_2m", "relative_humidity_2m")


def download_year(year):
    start, end = map(datetime.fromisoformat, season(year))
    response = get_json(ARCHIVE, {
        "latitude": ",".join(str(lat) for _, lat, _ in LOCATIONS),
        "longitude": ",".join(str(lon) for _, _, lon in LOCATIONS),
        "start_date": start.date().isoformat(), "end_date": (end - timedelta(days=1)).date().isoformat(),
        "hourly": ",".join(VARIABLES), "models": "era5_land", "timezone": TIMEZONE,
        "cell_selection": "nearest", "elevation": ",".join("nan" for _ in LOCATIONS),
    })
    if not isinstance(response, list) or len(response) != len(LOCATIONS):
        raise ValueError(f"Expected one ERA5-Land data series per location for {year}.")
    expected_times = [
        (start + timedelta(hours=hour)).isoformat(timespec="minutes")
        for hour in range((end - start).days * 24)
    ]
    for (name, lat, lon), series in zip(LOCATIONS, response):
        hourly = series["hourly"]
        units = series["hourly_units"]
        temp, humidity = (np.asarray(hourly[key], dtype=float) for key in VARIABLES)
        if (hourly["time"] != expected_times or units[VARIABLES[0]] != "°C" or units[VARIABLES[1]] != "%"
                or len(temp) != len(expected_times) or len(humidity) != len(expected_times)
                or not np.isfinite(temp).all() or not ((0 <= humidity) & (humidity <= 100)).all()):
            raise ValueError(f"Incomplete or invalid {year} ERA5-Land series for {name} Liwa.")
        yield from ((name, lat, lon, series["latitude"], series["longitude"], time, t, rh)
                    for time, t, rh in zip(expected_times, temp, humidity))


def download(years, output):
    rows = []
    for year in sorted(set(years)):
        rows.extend(download_year(year))
    groups = defaultdict(list)
    for site, _, _, _, _, time, temp, humidity in rows:
        groups[site, time[:7]].append((temp, humidity))
    monthly = [
        {"site": site, "month": month, "hours": len(values),
         "mean_temperature_c": round(float(temp), 2), "mean_relative_humidity_pct": round(float(rh), 2)}
        for (site, month), values in sorted(groups.items()) for temp, rh in [np.mean(values, axis=0)]
    ]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "hourly.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("site", "latitude", "longitude", "grid_latitude", "grid_longitude", "local_time",
                         "temperature_c", "relative_humidity_pct"))
        writer.writerows(rows)
    write_json(output / "summary.json", {
        "source": ARCHIVE, "dataset": "Copernicus Climate Change Service ERA5-Land via Open-Meteo",
        "timezone": TIMEZONE, "years": sorted(set(years)), "hours_across_sites": len(rows), "monthly": monthly,
    })
    print(f"Saved {len(rows):,} hourly records to {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, nargs="+", default=YEARS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        download(args.years, args.output)
    except (OSError, ValueError, requests.RequestException) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
