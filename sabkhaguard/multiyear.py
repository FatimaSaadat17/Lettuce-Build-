"""Train one-season and pooled-season U-Net models on a shared EAD polygon split."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile

import joblib
import numpy as np
import rasterio
import torch
from scipy.spatial import cKDTree

from .baseline import (BLOCK_METRES, BUFFER_METRES, CLASS_NAMES, FEATURES, SEED,
                       agriculture_mask, fit_forest, mapped_raster, predict_forest,
                       predictor_cube, raster_coordinates, scores, spatial_groups, write_raster)
from .datasets import write_json
from .unet import train_unet


CLASSES = (1, 3)


def polygon_holdout(coordinates, polygons, labels):
    """Choose one split using geography and label support before fitting either model."""
    blocks, groups = spatial_groups(coordinates)
    units = [np.unique(polygons[labels == code]) for code in CLASSES]
    if any(len(unit) < 4 for unit in units):
        raise ValueError("The expanded comparison needs four mapped polygons per class.")
    rng = np.random.default_rng(SEED)
    totals = np.array([np.count_nonzero(labels == code) for code in CLASSES])
    best = None
    for _ in range(128):
        test_units = np.concatenate([rng.choice(unit, max(2, min(len(unit) - 2, round(len(unit) * 0.4))),
                                               replace=False) for unit in units])
        test = np.flatnonzero(np.isin(polygons, test_units))
        test_groups = np.unique(groups[test])
        train = np.flatnonzero(~np.isin(groups, test_groups))
        train = train[cKDTree(coordinates[test]).query(coordinates[train])[0] >= BUFFER_METRES]
        if any(len(np.unique(polygons[train][labels[train] == code])) < 2 for code in CLASSES):
            continue
        test_counts = [np.count_nonzero(labels[test] == code) for code in CLASSES]
        rank = (float(np.abs(test_counts / totals - 0.25).sum()), -len(train))
        if best is None or rank < best[0]:
            best = (rank, train, test, blocks[test_groups].tolist())
    if best is None:
        raise ValueError("A buffered split with at least two polygons per class was not found.")
    return best[1:]


def imagery_metadata(path, src):
    tags = src.tags()
    manifest_path = path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    start = tags.get("start") or manifest.get("start")
    stop = tags.get("end_exclusive") or manifest.get("end_exclusive")
    if not start or not stop or start >= stop:
        raise ValueError(f"{path} needs a valid start and end_exclusive date in its tags or manifest.")
    scenes = manifest.get("scenes", [])
    return {"path": str(path), "start": start, "end_exclusive": stop,
            "scene_count": len(scenes) if scenes else None}


def compare(args, rasters):
    src = rasters[-1]
    if any((item.shape, item.transform, item.crs) != (src.shape, src.transform, src.crs)
           for item in rasters):
        raise ValueError("The seasonal composites must use the same grid and coordinate system.")
    seasons = [imagery_metadata(path, image) for path, image in zip(args.imagery, rasters)]
    if any(left["end_exclusive"] > right["start"] for left, right in zip(seasons, seasons[1:])):
        raise ValueError("Pass distinct, non-overlapping imagery dates in chronological order.")
    reference_cube, landcover = predictor_cube(src)
    cubes = [predictor_cube(image)[0] for image in rasters[:-1]] + [reference_cube]
    agriculture = agriculture_mask(src, landcover, args.farm_mask)
    reference_valid = agriculture & np.isfinite(cubes[-1]).all(axis=0)
    common_valid = reference_valid.copy()
    for cube in cubes[:-1]:
        common_valid &= np.isfinite(cube).all(axis=0)
    owners, overlaps, ratings = mapped_raster(src, args.labels)
    lookup = np.zeros(len(ratings) + 1, dtype=np.uint8)
    for unit, code in ratings.items():
        lookup[unit] = code
    labeled = lookup[owners]
    rows, cols = np.nonzero(common_valid & (overlaps == 1) & np.isin(labeled, CLASSES))
    polygons, labels = owners[rows, cols], labeled[rows, cols]
    coordinates = raster_coordinates(src, rows, cols)
    train, test, blocks = polygon_holdout(coordinates, polygons, labels)
    print(f"Training locations: {len(train)}. Test locations: {len(test)}. Seasons: {len(cubes)}.", flush=True)

    class_codes = {code: CLASS_NAMES[code] for code in CLASSES}
    partitions = {"train": train, "holdout": test}
    counts = {name: {CLASS_NAMES[code]: int(np.count_nonzero(labels[indices] == code)) for code in CLASSES}
              for name, indices in partitions.items()}
    entity_counts = {name: len(np.unique(polygons[indices])) for name, indices in partitions.items()}
    support = {name: {CLASS_NAMES[code]: len(np.unique(polygons[indices][labels[indices] == code]))
                      for code in CLASSES} for name, indices in partitions.items()}
    report = {
        "metric_scope": "Historical EAD map agreement on the last season",
        "imagery": seasons, "evaluation_imagery": seasons[-1], "seed": SEED,
        "labels": str(args.labels), "class_codes": class_codes, "features": FEATURES,
        "pixel_counts": counts, "entity_counts": entity_counts, "polygon_counts_by_class": support,
        "holdout_block_ids": blocks, "block_metres": BLOCK_METRES, "buffer_metres": BUFFER_METRES,
        "candidate_agriculture_pixels": int(reference_valid.sum()),
        "agriculture_pixels_valid_all_seasons": int(common_valid.sum()),
        "eligible_label_pixels": len(labels), "pixels_excluded_by_spatial_split": len(labels) - len(train) - len(test),
        "training_locations": len(train), "training_observations": len(train) * len(cubes),
        "interpretation": "Seasonal observations reuse the same historical labels. Field accuracy is unknown.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    train_rows, train_cols, truth = rows[train], cols[train], labels[train]
    test_rows, test_cols = rows[test], cols[test]
    training_features = np.stack([cube[:, train_rows, train_cols].T for cube in cubes])
    prepared_path = args.output / "training_features.npz"
    np.savez_compressed(
        prepared_path, training_features=training_features, training_labels=truth,
        training_pixels=np.column_stack((train_rows, train_cols)), training_polygon_indices=polygons[train],
        holdout_features=cubes[-1][:, test_rows, test_cols].T, holdout_labels=labels[test],
        holdout_pixels=np.column_stack((test_rows, test_cols)), holdout_polygon_indices=polygons[test],
        feature_names=FEATURES, season_starts=[season["start"] for season in seasons],
    )
    report["preprocessing"] = {
        "features_archive": prepared_path.name, "training_array_shape": training_features.shape,
        "mask": "Agriculture, finite spectral features in every season, and one mapped low/high label",
        "spectral_inputs": "Six surface reflectance bands and NDVI, NDMI and SI1",
        "unet_normalization": "Channel means and standard deviations from training pixels only",
    }
    print(f"Saved preprocessed features {training_features.shape} to {prepared_path}", flush=True)
    model_metadata = {"features": FEATURES, "class_codes": class_codes, "label_source": "Historical EAD map"}
    regimes = {"single_season": 1}
    if args.benchmark_seasons:
        regimes["benchmark_seasons"] = args.benchmark_seasons
    regimes["pooled_seasons"] = len(cubes)
    report["training_windows"] = {name: seasons[-count:] for name, count in regimes.items()}
    for regime, count in regimes.items():
        training_cubes = cubes[-count:]
        print(f"Fitting {regime} with {count} composite(s)", flush=True)
        suffix = "pooled" if regime == "pooled_seasons" else regime
        unet_risk, checkpoint, unet_settings = train_unet(
            cubes[-1], reference_valid, src.transform, train_rows, train_cols, truth,
            CLASSES, BLOCK_METRES, SEED, args.epochs, training_cubes=training_cubes,
        )
        models = {}
        torch.save({**model_metadata, **checkpoint, "block_metres": BLOCK_METRES}, args.output / f"unet_{suffix}.pt")
        risks = {"unet": unet_risk}
        if args.model == "compare":
            samples = training_features[-count:].reshape(-1, len(FEATURES))
            forest = fit_forest(samples, np.tile(truth, count))
            risks["rf"] = predict_forest(forest, cubes[-1], reference_valid)
            joblib.dump({**model_metadata, "model": forest}, args.output / f"rf_{suffix}.joblib", compress=3)
        for key, risk in risks.items():
            model = {"train_metrics": scores(truth, risk[train_rows, train_cols], CLASSES),
                     "metrics": scores(labels[test], risk[rows[test], cols[test]], CLASSES)}
            if key == "unet":
                model["training"] = unet_settings
            path = args.output / f"{key}_{suffix}.tif"
            write_raster(path, src, risk[None], ("class_code",), 0,
                         {"algorithm": key, "label_source": "Historical EAD map", "training_regime": regime,
                          "class_codes": json.dumps(class_codes)})
            model["map"] = path.name
            models[key] = model
        report[regime] = models

    models = report["pooled_seasons"]
    selected = max(models, key=lambda key: (models[key]["metrics"]["macro_f1"],
                                            models[key]["metrics"]["macro_iou"], key == "rf"))
    selected_path = args.output / "selected_pooled.tif"
    copyfile(args.output / models[selected]["map"], selected_path)
    report.update(models=models, selected_model=selected, selected_map=selected_path.name)
    path = args.output / "multiyear_comparison.json"
    write_json(path, report)
    print(f"Saved {path}. Selected {selected} for the pooled map.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagery", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", type=Path, default=Path("data/raw/ead-liwa-0-50cm.geojson"))
    parser.add_argument("--farm-mask", type=Path)
    parser.add_argument("--model", choices=("unet", "compare"), default="unet",
                        help="Use U-Net or reproduce the historical Random Forest comparison")
    parser.add_argument("--output", type=Path, default=Path("outputs/2026-expanded"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--benchmark-seasons", type=int,
                        help="Also fit on this many of the most recent seasons using the same split")
    args = parser.parse_args()
    if len(args.imagery) < 2 or args.epochs < 1:
        parser.error("Provide at least two seasonal composites and a positive epoch count.")
    if args.benchmark_seasons is not None and not 1 < args.benchmark_seasons < len(args.imagery):
        parser.error("--benchmark-seasons must be between one and the full number of seasons, exclusive.")
    try:
        with ExitStack() as stack:
            rasters = [stack.enter_context(rasterio.open(path)) for path in args.imagery]
            compare(args, rasters)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
