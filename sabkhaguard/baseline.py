"""Generate Liwa screening indices and evaluate Random Forest or U-Net."""

import argparse
import csv
import json
from datetime import date
from pathlib import Path
from shutil import copyfile

import joblib
import numpy as np
import rasterio
from rasterio.enums import MergeAlg
from rasterio.features import rasterize
from rasterio.warp import transform, transform_geom
from scipy.spatial import cKDTree
from shapely.geometry import mapping, shape
from shapely.validation import make_valid
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, jaccard_score
from sklearn.model_selection import GroupShuffleSplit

from .datasets import BANDS, CRS, LIWA, NODATA, STACK, season, write_json


FEATURES = (*BANDS, "NDVI", "NDMI", "SI1")
CLASS_NAMES = {1: "low", 2: "moderate", 3: "high"}
BLOCK_METRES = 5000
BUFFER_METRES = 1000
SEED = 42
DEFAULT_EPOCHS = 30
# Published EAD/AD-SDI ordinal categories, including the 2–<4 and 8–<16 intervals.
EAD_CLASSES = {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3}
FIELD_COLUMNS = ("sample_id", "farm_id", "longitude", "latitude", "sampled_on",
                 "depth_top_cm", "depth_bottom_cm", "ece_ds_m")


def normalized_difference(left, right):
    left, right = np.maximum(left, 0), np.maximum(right, 0)
    total = left + right
    return np.divide(left - right, total, out=np.full_like(total, np.nan), where=total > 0)


def predictor_cube(src):
    if src.crs != CRS or src.count != len(STACK):
        raise ValueError(f"Expected the {len(STACK)}-band Liwa stack in {CRS}.")
    if any(src.descriptions) and src.descriptions != STACK:
        raise ValueError(f"Expected raster band order {', '.join(STACK)}.")
    stack = src.read(masked=True, out_dtype="float32").filled(np.nan)
    stack[stack == NODATA] = np.nan
    blue, _, red, nir, swir, _ = stack[:-1]
    # The brightness proxy is only defined here for nonnegative surface reflectances.
    si1 = np.sqrt(np.maximum(blue, 0) * np.maximum(red, 0))
    cube = np.concatenate((stack[:-1], [normalized_difference(nir, red),
                                      normalized_difference(nir, swir), si1]))
    return cube, stack[-1]


def polygons(geojson, crs):
    data = json.loads(geojson.read_text())
    for feature in data["features"]:
        if feature["geometry"] is None:
            continue
        geometry = make_valid(shape(feature["geometry"]))
        parts = geometry.geoms if hasattr(geometry, "geoms") else (geometry,)
        for part in parts:
            if part.geom_type in {"Polygon", "MultiPolygon"} and not part.is_empty:
                yield transform_geom("EPSG:4326", crs, mapping(part)), feature.get("properties") or {}


def agriculture_mask(src, landcover, path):
    if path is None:
        return np.isin(landcover, (10, 40))
    farms = [geom for geom, _ in polygons(path, src.crs)]
    if not farms:
        raise ValueError("Farm GeoJSON contains no usable polygons.")
    return rasterize(farms, out_shape=src.shape, transform=src.transform).astype(bool)


def raster_coordinates(src, rows, cols):
    x, y = rasterio.transform.xy(src.transform, rows, cols)
    return np.column_stack((x, y))


def spatial_groups(coordinates):
    squares = np.floor(coordinates / BLOCK_METRES).astype(int)
    return np.unique(squares, axis=0, return_inverse=True)


def mapped_raster(src, path):
    # Allocate a single integer to each source polygon, including its multipart geometries.
    polygon_ids = {}
    labels = {}
    shapes = []
    for geom, properties in polygons(path, src.crs):
        rating = properties.get("RATING")
        if rating not in EAD_CLASSES:
            continue
        oid = properties["OBJECTID"]
        polygon_id = polygon_ids.setdefault(oid, len(polygon_ids) + 1)
        labels[polygon_id] = EAD_CLASSES[rating]
        shapes.append((geom, polygon_id))
    if not shapes:
        raise ValueError("No EAD mapped polygons have recognized ratings.")
    options = {"out_shape": src.shape, "transform": src.transform, "dtype": "int32"}
    owner = rasterize(shapes, **options)
    overlaps = rasterize(((geom, 1) for geom, _ in shapes), **options, merge_alg=MergeAlg.add)
    return owner, overlaps, labels


def mapped_samples(src, valid, path, binary):
    owner, overlaps, labels = mapped_raster(src, path)
    rows, cols = np.nonzero(valid & (owner > 0) & (overlaps == 1))
    coordinates = raster_coordinates(src, rows, cols)
    _, groups = spatial_groups(coordinates)
    owners = owner[rows, cols]
    rng = np.random.default_rng(SEED)
    selected = []
    for polygon_id in sorted(np.unique(owners)):
        if binary and labels[polygon_id] == 2:
            continue
        candidates = np.flatnonzero(owners == polygon_id)
        # Keep a polygon in a single spatial block to avoid reusing the same mapped unit.
        block = np.bincount(groups[candidates]).argmax()
        candidates = candidates[groups[candidates] == block]
        selected.extend(rng.choice(candidates, size=min(32, len(candidates)), replace=False))
    selected = np.asarray(selected, dtype=int)
    used_owners = owners[selected]
    return (rows[selected], cols[selected], coordinates[selected], used_owners,
            np.array([labels[i] for i in used_owners], dtype="uint8"))


def classify_ece(ece):
    return int(np.searchsorted([4, 16], ece, side="right") + 1)


def field_samples(src, valid, path, year, depth):
    start, stop = map(date.fromisoformat, season(year))
    tags = src.tags()
    if "start" in tags and (tags["start"], tags.get("end_exclusive")) != season(year):
        raise ValueError("The imagery date range does not match --year.")
    measurements = {}
    sample_ids = set()
    excluded = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not set(FIELD_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing field CSV columns. Expected {', '.join(FIELD_COLUMNS)}.")
        for line, record in enumerate(reader, start=2):
            try:
                identifier = record["sample_id"].strip()
                farm = record["farm_id"].strip()
                sampled = date.fromisoformat(record["sampled_on"])
                lon, lat = float(record["longitude"]), float(record["latitude"])
                ece = float(record["ece_ds_m"])
                top = float(record["depth_top_cm"])
                bottom = float(record["depth_bottom_cm"])
                if not identifier or identifier in sample_ids or not farm:
                    raise ValueError("Sample IDs must be unique and farm IDs must be present.")
                if not (-180 <= lon <= 180 and -90 <= lat <= 90 and np.isfinite(ece)
                        and ece >= 0 and np.isfinite(bottom) and 0 <= top < bottom):
                    raise ValueError("Invalid coordinates, depth or ECe.")
            except (AttributeError, ValueError, TypeError) as error:
                raise ValueError(f"Field CSV row {line}: {error}") from error
            sample_ids.add(identifier)
            west, south, east, north = LIWA
            if (not start <= sampled < stop or top != 0 or bottom != depth
                    or not (west <= lon <= east and south <= lat <= north)):
                excluded += 1
                continue
            x, y = transform("EPSG:4326", src.crs, [lon], [lat])
            row, col = src.index(x[0], y[0])
            if not (0 <= row < src.height and 0 <= col < src.width and valid[row, col]):
                excluded += 1
                continue
            farms = measurements.setdefault((row, col), {})
            farms.setdefault(farm, []).append(ece)
    if any(len(farms) > 1 for farms in measurements.values()):
        raise ValueError("Some raster pixels contain measurements from multiple farms. Check the IDs or grid.")
    rows, cols, farms, labels = [], [], [], []
    for (row, col), measurement in measurements.items():
        farm, values = next(iter(measurement.items()))
        rows.append(row)
        cols.append(col)
        farms.append(farm)
        labels.append(classify_ece(np.median(values)))
    print(f"Field samples excluded by depth, date, extent or image mask: {excluded}", flush=True)
    rows, cols = np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
    return rows, cols, raster_coordinates(src, rows, cols), np.asarray(farms), np.asarray(labels)


def holdout(coordinates, entities, labels, class_ids):
    squares, groups = spatial_groups(coordinates)
    wanted = set(class_ids)
    counts = {CLASS_NAMES[i]: int(np.count_nonzero(labels == i)) for i in class_ids}
    if len(squares) < 2 or set(labels) != wanted:
        raise ValueError(f"Insufficient samples for a geographic split. Class pixel counts: {counts}.")
    splitter = GroupShuffleSplit(n_splits=256, test_size=0.25, random_state=SEED)
    for train, test in splitter.split(coordinates, labels, groups):
        if set(labels[test]) != wanted:
            continue
        # Drop shared farms or polygons as well as any nearby rows across block boundaries.
        distances = cKDTree(coordinates[test]).query(coordinates[train])[0]
        train = train[(distances >= BUFFER_METRES) & ~np.isin(entities[train], entities[test])]
        if set(labels[train]) == wanted:
            return train, test, squares[np.unique(groups[test])].tolist()
    raise ValueError(f"No geographically separated split represents every class on both sides. "
                     f"Class pixel counts: {counts}.")


def scores(truth, prediction, classes):
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=classes, zero_division=0,
    )
    iou = jaccard_score(truth, prediction, labels=classes, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "confusion_matrix_order": [CLASS_NAMES[code] for code in classes],
        "confusion_matrix": confusion_matrix(truth, prediction, labels=classes).tolist(),
        "macro_f1": float(f1.mean()), "macro_iou": float(iou.mean()),
        "classes": {CLASS_NAMES[code]: {
            "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i]), "iou": float(iou[i]), "support": int(support[i]),
        } for i, code in enumerate(classes)},
    }


def write_raster(path, src, values, names, nodata, tags, colormap=None):
    profile = {"driver": "GTiff", "width": src.width, "height": src.height,
               "crs": src.crs, "transform": src.transform, "count": len(values),
               "dtype": values.dtype, "nodata": nodata, "compress": "deflate", "tiled": True}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(values)
        dst.descriptions = names
        dst.update_tags(**tags)
        if colormap is None and names[0] == "class_code":
            colormap = {0: (0, 0, 0, 0), 1: (26, 152, 80, 255),
                        2: (254, 224, 139, 255), 3: (215, 48, 39, 255)}
        if colormap is not None:
            dst.write_colormap(1, colormap)


def fit_forest(samples, labels):
    forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                    class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    return forest.fit(samples, labels)


def predict_forest(forest, cube, valid):
    risk = np.zeros(valid.shape, dtype="uint8")
    target = np.flatnonzero(valid)
    inputs = cube.reshape(len(FEATURES), -1)
    for start in range(0, len(target), 50_000):
        pixels = target[start:start + 50_000]
        risk.flat[pixels] = forest.predict(inputs[:, pixels].T)
    return risk


def fit_random_forest(cube, valid, rows, cols, labels):
    forest = fit_forest(cube[:, rows, cols].T, labels)
    return predict_forest(forest, cube, valid), forest


def train(args, src, cube, valid):
    field = args.action == "field"
    if field:
        sample = field_samples(src, valid, args.labels, args.year, args.depth_bottom)
        class_ids = (1, 2, 3)
        label_source = "measured soil ECe"
    else:
        sample = mapped_samples(src, valid, args.labels, args.binary)
        class_ids = (1, 3) if args.binary else (1, 2, 3)
        label_source = "EAD mapped soil survey polygons (weak labels)"
    rows, cols, coordinates, entities, labels = sample
    train_rows, test_rows, test_blocks = holdout(coordinates, entities, labels, class_ids)
    training = rows[train_rows], cols[train_rows], labels[train_rows]
    common = {
        "imagery": str(args.imagery), "labels": str(args.labels), "label_source": label_source,
        "seed": SEED, "block_metres": BLOCK_METRES, "buffer_metres": BUFFER_METRES,
        "class_codes": {code: CLASS_NAMES[code] for code in class_ids},
        "candidate_agriculture_pixels": int(valid.sum()),
        "holdout_block_ids": test_blocks, "feature_names": FEATURES,
        "pixel_counts": {name: {CLASS_NAMES[code]: int(np.count_nonzero(labels[ids] == code))
                                for code in class_ids}
                         for name, ids in {"train": train_rows, "holdout": test_rows}.items()},
        "entity_counts": {name: len(set(entities[ids]))
                          for name, ids in {"train": train_rows, "holdout": test_rows}.items()},
    }
    if field:
        common["season"] = season(args.year)
        common["depth_cm"] = [0, args.depth_bottom]
    else:
        common["interpretation"] = "Scores measure agreement with historical EAD mapped categories. Field validation unavailable."

    metrics_key = "field_holdout_metrics" if field else "mapped_holdout_metrics"
    suffix = "field_salinity" if field else "ead_experiment"
    algorithms = ("rf", "unet") if args.model == "compare" else (args.model,)
    comparison = {}
    for algorithm in algorithms:
        name = f"{algorithm}_{suffix}"
        output = args.output / name
        metadata = {"features": FEATURES, "class_codes": common["class_codes"],
                    "label_source": label_source}
        report = {**common, "algorithm": algorithm}
        if algorithm == "rf":
            risk, model = fit_random_forest(cube, valid, *training)
            joblib.dump({**metadata, "model": model}, output.with_suffix(".joblib"), compress=3)
        else:
            import torch

            from .unet import train_unet

            risk, checkpoint, settings = train_unet(cube, valid, src.transform, *training, class_ids,
                                                    BLOCK_METRES, SEED, args.epochs)
            report["training"] = settings
            torch.save({**metadata, **checkpoint, "block_metres": BLOCK_METRES}, output.with_suffix(".pt"))

        map_path = output.with_suffix(".tif")
        report[metrics_key] = scores(labels[test_rows], risk[rows[test_rows], cols[test_rows]], class_ids)
        write_raster(map_path, src, risk[None], ("class_code",), 0,
                     {"label_source": label_source, "class_codes": json.dumps(common["class_codes"]),
                      "algorithm": algorithm})
        report_path = output.with_suffix(".json")
        write_json(report_path, report)
        comparison[algorithm] = {"metrics": report[metrics_key], "report": report_path.name,
                                 "map": map_path.name}
        print(json.dumps(report, indent=2), flush=True)

    if args.model == "compare":
        selected = max(algorithms, key=lambda name: (comparison[name]["metrics"]["macro_f1"],
                                                      comparison[name]["metrics"]["macro_iou"], name == "rf"))
        selected_map = args.output / f"step1_{suffix}_selected.tif"
        copyfile(args.output / comparison[selected]["map"], selected_map)
        comparison_path = args.output / f"step1_{suffix}_comparison.json"
        write_json(comparison_path, {**common, "metric_scope": metrics_key, "models": comparison,
                                    "selection_rule": "Highest holdout macro F1, then macro IoU, then Random Forest on a tie.",
                                    "selected_model": selected, "selected_map": selected_map.name,
                                    "selection_note": "Provisional selection on this holdout. Independent evaluation is still needed."})
        print(f"Selected {selected}. Saved {selected_map} and {comparison_path}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    screening = modes.add_parser("screen", help="Export NDVI, NDMI and SI1 screening layers")
    mapped = modes.add_parser("mapped", help="Fit experimental models to EAD mapped categories")
    field = modes.add_parser("field", help="Fit and evaluate models using measured soil ECe")
    for mode in (screening, mapped, field):
        mode.add_argument("--imagery", type=Path, required=True)
        mode.add_argument("--output", type=Path, required=True)
        mode.add_argument("--farm-mask", type=Path, help="WGS84 GeoJSON farm polygons")
    for mode in (mapped, field):
        mode.add_argument("--model", choices=("rf", "unet", "compare"), default="rf")
        mode.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="U-Net training epochs")
    mapped.add_argument("--labels", type=Path, default=Path("data/raw/ead-liwa-0-50cm.geojson"))
    mapped.add_argument("--binary", action="store_true", help="Fit to low and high mapped classes only")
    field.add_argument("--labels", type=Path, required=True)
    field.add_argument("--year", type=int, required=True)
    field.add_argument("--depth-bottom", type=int, choices=(25, 50), default=25)
    args = parser.parse_args()
    if getattr(args, "epochs", 1) < 1:
        parser.error("--epochs must be positive")

    try:
        with rasterio.open(args.imagery) as src:
            cube, landcover = predictor_cube(src)
            valid = agriculture_mask(src, landcover, args.farm_mask) & np.isfinite(cube).all(axis=0)
            if not np.any(valid):
                raise ValueError("The imagery has no usable pixels within the agriculture mask.")
            args.output.mkdir(parents=True, exist_ok=True)
            if args.action == "screen":
                names = FEATURES[len(BANDS):]
                indices = np.where(valid, cube[-len(names):], NODATA)
                path = args.output / "liwa_screening_indices.tif"
                write_raster(path, src, indices, names, NODATA,
                             {"interpretation": "Spectral indicators for agricultural stress screening"})
                print(f"Saved {path} with {valid.sum():,} candidate agriculture pixels.", flush=True)
            else:
                train(args, src, cube, valid)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
