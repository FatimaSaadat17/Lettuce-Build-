"""Public soil and satellite inputs for the Random Forest baseline."""

import argparse
import json
import math
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds, transform_geom
from shapely.geometry import box, mapping, shape


LIWA = (53.3, 22.95, 54.6, 23.5)
CRS = "EPSG:32639"
YEARS = (2024, 2025, 2026)
BANDS = ("B2", "B3", "B4", "B8", "B11", "B12")
STAC_BANDS = ("blue", "green", "red", "nir", "swir16", "swir22")
STACK = (*BANDS, "landcover")
NODATA = -9999
CLEAR_SCL = (4, 5, 6)
REFLECTANCE_CONVENTION = "STAC scale applied to pre-baseline-04.00 or already BOA-offset-adjusted COGs"
EAD_LAYER = (
    "https://arcgis.sdi.abudhabi.ae/agspublish/rest/services/"
    "OpenData/ADSDI_OpenData/MapServer/181"
)
STAC = "https://earth-search.aws.element84.com/v1/search"
GEE_SENTINEL = "COPERNICUS/S2_SR_HARMONIZED"
COPERNICUS_CATALOG = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
WORLDCOVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"


def season(year):
    return f"{year}-01-01", f"{year}-04-01"


def acquisition_window(year, month):
    if month is None:
        return season(year), str(year)
    start = date(year, month, 1).isoformat()
    stop = date(year + (month == 12), month % 12 + 1, 1).isoformat()
    return (start, stop), start[:7]


def get_json(url, params=None):
    response = requests.get(url, params=params, timeout=90)
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise ValueError(f"{url} returned {data['error']}")
    return data


def catalog_window(window):
    start, stop = window
    footprint = box(*LIWA).wkt
    params = {
        "$filter": (
            "Collection/Name eq 'SENTINEL-2' and "
            "Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and "
            "att/OData.CSC.StringAttribute/Value eq 'S2MSI2A') and "
            f"OData.CSC.Intersects(area=geography'SRID=4326;{footprint}') and "
            f"ContentDate/Start ge {start}T00:00:00.000Z and ContentDate/Start lt {stop}T00:00:00.000Z"
        ),
        "$select": "Id,Name,ContentDate",
        "$count": "true",
        "$top": 1000,
    }
    page = get_json(COPERNICUS_CATALOG, params)
    expected = page["@odata.count"]
    products = page["value"]
    while page.get("@odata.nextLink"):
        page = get_json(page["@odata.nextLink"])
        products.extend(page["value"])
    if len(products) != expected or len({item["Id"] for item in products}) != expected:
        raise ValueError(f"Incomplete Copernicus catalog response for {start} to {stop}.")

    scenes = []
    unique_acquisitions = set()
    for product in sorted(products, key=lambda item: (item["ContentDate"]["Start"], item["Name"])):
        name = product["Name"]
        parts = name.split("_")
        if len(parts) != 7 or parts[1] != "MSIL2A" or not parts[5].startswith("T"):
            raise ValueError(f"Unrecognized Sentinel-2 Level-2A product name: {name}")
        unique_acquisitions.add((parts[0], parts[2], parts[5]))
        scenes.append({"id": product["Id"], "name": name, "start": product["ContentDate"]["Start"]})
    print(f"{start} to {stop}: {expected} tile products, {len(unique_acquisitions)} unique tile acquisitions", flush=True)
    return {"start": str(start), "end_exclusive": str(stop), "tile_products": expected,
            "unique_tile_acquisitions": len(unique_acquisitions), "products": scenes}


def inventory(start, stop, output):
    if start >= stop:
        raise ValueError("The inventory start date must precede its end date.")
    windows = [(max(start, date(year, 1, 1)), min(stop, date(year + 1, 1, 1)))
               for year in range(start.year, stop.year + 1) if date(year, 1, 1) < stop]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(catalog_window, windows))
    report = {"source": COPERNICUS_CATALOG, "bounds_wgs84": LIWA, "start": str(start),
              "end_exclusive": str(stop), "product_type": "S2MSI2A",
              "tile_products": sum(item["tile_products"] for item in results),
              "unique_tile_acquisitions": sum(item["unique_tile_acquisitions"] for item in results),
              "years": results}
    write_json(output, report)
    print(f"Saved {report['tile_products']:,} catalog products to {output}", flush=True)


def download_arcgis_layer(layer, output, fields, where="1=1", batch_size=100):
    params = {
        "where": where,
        "geometry": ",".join(map(str, LIWA)),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
    }
    query = f"{layer}/query"
    object_ids = sorted(set(get_json(query, {**params, "returnIdsOnly": "true", "f": "json"})
                            .get("objectIds") or []))
    def fetch(offset):
        page = get_json(query, {
            "objectIds": ",".join(map(str, object_ids[offset:offset + batch_size])),
            "outSR": 4326, "returnGeometry": "true", "geometryPrecision": 6, "f": "geojson",
            "outFields": fields,
        })
        return page["features"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        features = [feature for page in pool.map(fetch, range(0, len(object_ids), batch_size)) for feature in page]
    features.sort(key=lambda feature: feature["properties"]["OBJECTID"])
    if not object_ids or [f["properties"]["OBJECTID"] for f in features] != object_ids:
        raise ValueError(f"Incomplete download from {layer}. Expected {len(object_ids)} distinct features.")
    write_json(output, {"type": "FeatureCollection", "source": layer, "features": features})
    print(f"Saved {len(features)} features to {output}", flush=True)


def download_soil(output):
    download_arcgis_layer(EAD_LAYER, output,
                          "OBJECTID,CATEGORY,RATING,CREATEDON,VALIDATEDON,CAPTURESOURCE,CONFIDENCELEVEL")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2 if path.suffix == ".json" else None) + "\n")


def earth_engine(project, years, month=None):
    import ee

    ee.Initialize(project=project)
    area = ee.Geometry.Rectangle(LIWA, geodesic=False)
    landcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").rename("landcover")

    def mask(image):
        clear = image.select("SCL").remap(list(CLEAR_SCL), [1] * len(CLEAR_SCL), 0)
        bands = image.select(list(BANDS)).multiply(0.0001)
        return bands.updateMask(clear).updateMask(bands.mask().reduce(ee.Reducer.min()))

    for year in years:
        (start, stop), period = acquisition_window(year, month)
        images = ee.ImageCollection(GEE_SENTINEL).filterBounds(area).filterDate(start, stop)
        scenes = images.aggregate_array("system:index").getInfo()
        if not scenes:
            raise ValueError(f"Earth Engine returned no Sentinel-2 images for {period}.")
        stack = images.map(mask).median().addBands(landcover).select(list(STACK))
        name = f"liwa-gee-{period}"
        task = ee.batch.Export.image.toDrive(
            image=stack.toFloat().unmask(NODATA, sameFootprint=False),
            description=name, folder="SabkhaGuard", fileNamePrefix=name,
            region=area, crs=CRS, crsTransform=[20, 0, 0, 0, -20, 0],
            maxPixels=100_000_000, fileFormat="GeoTIFF",
            formatOptions={"cloudOptimized": True, "noData": NODATA},
        )
        task.start()
        write_json(Path("data/raw") / f"{name}.json", {
            "source": "Google Earth Engine", "collection": GEE_SENTINEL, "task_id": task.id,
            "start": start, "end_exclusive": stop, "scenes": scenes, "grid_resolution_m": 20,
        })
        print(f"Started {name}: {task.id}", flush=True)


def search_scenes(year, per_tile, month=None):
    (start, stop), period = acquisition_window(year, month)
    params = {
        "collections": "sentinel-2-l2a", "bbox": ",".join(map(str, LIWA)),
        "datetime": f"{start}T00:00:00Z/{stop}T00:00:00Z", "limit": 100,
    }
    grouped = defaultdict(list)
    footprint = box(*LIWA)
    url = STAC
    while url:
        page = get_json(url, params)
        for item in page["features"]:
            props = item["properties"]
            assets = item["assets"]
            if not all(assets.get(key, {}).get("href", "").endswith(".tif")
                       for key in (*STAC_BANDS, "scl")):
                continue
            if props["datetime"][:10] >= stop:
                continue
            # Before baseline 04.00 there was no BOA offset. For later COGs,
            # use only those flagged as already corrected to avoid ambiguous metadata.
            baseline = props.get("s2:processing_baseline")
            if props.get("earthsearch:boa_offset_applied") is not True and not (
                baseline and float(baseline) < 4
            ):
                continue
            overlap = shape(item["geometry"]).intersection(footprint).area
            if overlap > 0:
                grouped[props["grid:code"]].append((overlap, item))
        url = next((link["href"] for link in page["links"] if link["rel"] == "next"), None)
        params = None

    selected = []
    for tile, candidates in sorted(grouped.items()):
        largest_overlap = max(overlap for overlap, _ in candidates)
        items = (item for overlap, item in candidates if overlap >= 0.9 * largest_overlap)
        ranked = sorted(items, key=lambda item: (item["properties"]["eo:cloud_cover"], item["id"]))
        dates = set()
        for item in ranked:
            date = item["properties"]["datetime"][:10]
            if date in dates:
                continue
            selected.append(item)
            dates.add(date)
            if len(dates) == per_tile:
                break
        print(f"{period} {tile}: {', '.join(sorted(dates))}", flush=True)
    if not selected:
        raise ValueError(f"Earth Search returned no compatible Sentinel-2 COGs for {period} in Liwa.")
    return selected


def grid(resolution):
    west, south, east, north = transform_bounds("EPSG:4326", CRS, *LIWA)
    left = math.floor(west / resolution) * resolution
    top = math.ceil(north / resolution) * resolution
    width = math.ceil((east - left) / resolution)
    height = math.ceil((top - south) / resolution)
    return {"crs": CRS, "transform": from_origin(left, top, resolution, resolution),
            "width": width, "height": height}


def reproject_asset(url, target, overview=None):
    options = {} if overview is None else {"OVERVIEW_LEVEL": str(overview)}
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3",
                      GDAL_HTTP_CONNECTTIMEOUT="15", GDAL_HTTP_TIMEOUT="60"):
        with rasterio.open(url, **options) as source, WarpedVRT(
            source, **target, resampling=Resampling.nearest, nodata=0,
        ) as vrt:
            return vrt.read(1)


def stac_scene(item, target):
    assets = item["assets"]
    scl = reproject_asset(assets["scl"]["href"], target, overview=0)
    clear = np.isin(scl, CLEAR_SCL)
    bands = []
    for key in STAC_BANDS:
        asset = assets[key]
        encoding = asset["raster:bands"][0]
        # Read the approximately 40 m overview for either native input resolution.
        overview = 1 if encoding["spatial_resolution"] == 10 else 0
        values = reproject_asset(asset["href"], target, overview=overview)
        clear &= values != encoding["nodata"]
        bands.append(values.astype("float32") * encoding["scale"])
    stack = np.stack(bands)
    stack[:, ~clear] = np.nan
    return stack


def worldcover(target):
    landcover = np.zeros((target["height"], target["width"]), dtype="uint8")
    for tile in ("N21E051", "N21E054"):
        values = reproject_asset(f"{WORLDCOVER}ESA_WorldCover_10m_2021_v200_{tile}_Map.tif", target)
        landcover[values != 0] = values[values != 0]
    return landcover


def earth_search(output, years, resolution, per_tile, month=None):
    target = grid(resolution)
    output.mkdir(parents=True, exist_ok=True)
    landcover = worldcover(target)
    footprint = transform_geom("EPSG:4326", CRS, mapping(box(*LIWA).segmentize(0.01)))
    within_liwa = geometry_mask([footprint], out_shape=landcover.shape,
                                transform=target["transform"], invert=True)
    landcover[~within_liwa] = 0
    for year in years:
        (start, stop), period = acquisition_window(year, month)
        items = search_scenes(year, per_tile, month)
        print(f"Reading {len(items)} Sentinel-2 scenes for {period}", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            scenes = list(pool.map(lambda item: stac_scene(item, target), items))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            # Composite one band at a time to limit memory usage.
            composite = np.stack([np.nanmedian(np.stack([scene[i] for scene in scenes]), axis=0)
                                  for i in range(len(BANDS))])
        del scenes
        composite[:, ~within_liwa] = np.nan
        path = output / f"liwa-stac-{period}.tif"
        temporary = path.with_suffix(".working.tif")
        with rasterio.open(temporary, "w", **target, count=len(STACK), dtype="float32",
                           driver="GTiff", nodata=NODATA, compress="deflate", tiled=True) as dst:
            dst.write(np.nan_to_num(composite, nan=NODATA), list(range(1, len(BANDS) + 1)))
            dst.write(landcover.astype("float32"), len(STACK))
            dst.descriptions = STACK
            dst.update_tags(source=STAC, start=start, end_exclusive=stop)
        temporary.replace(path)
        write_json(path.with_suffix(".json"), {
            "source": STAC, "collection": "sentinel-2-l2a", "bounds_wgs84": LIWA,
            "start": start, "end_exclusive": stop, "grid_resolution_m": resolution,
            "landcover": "ESA WorldCover 2021 v200", "clear_scl": CLEAR_SCL,
            "sentinel2_cog_overview_m": 40,
            "reflectance": REFLECTANCE_CONVENTION,
            "scenes": [{"id": item["id"], "date": item["properties"]["datetime"],
                        "cloud_cover_pct": item["properties"]["eo:cloud_cover"],
                        "processing_baseline": item["properties"].get("s2:processing_baseline"),
                        "boa_offset_applied": item["properties"].get("earthsearch:boa_offset_applied")}
                       for item in items],
        })
        print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    soil = actions.add_parser("soil", help="Download EAD's mapped salinity polygons")
    soil.add_argument("--output", type=Path, default=Path("data/raw/ead-liwa-0-50cm.geojson"))
    catalog = actions.add_parser("inventory", help="List Copernicus Sentinel-2 L2A tile products intersecting Liwa")
    catalog.add_argument("--start", type=date.fromisoformat, required=True)
    catalog.add_argument("--end", type=date.fromisoformat, required=True, help="Exclusive end date")
    catalog.add_argument("--output", type=Path, required=True)
    gee = actions.add_parser("gee", help="Export seasonal composites from Earth Engine to Drive")
    gee.add_argument("--project", required=True)
    stac = actions.add_parser("stac", help="Download Sentinel-2 without an Earth Engine login")
    stac.add_argument("--output", type=Path, default=Path("data/raw"))
    stac.add_argument("--resolution", type=int, default=60, choices=(60, 80, 100))
    stac.add_argument("--per-tile", type=int, default=2, choices=(1, 2, 3))
    for imagery in (gee, stac):
        imagery.add_argument("--years", type=int, nargs="+")
        imagery.add_argument("--month", type=int, metavar="MONTH", choices=range(1, 13),
                             help="Acquire only this calendar month (requires a single --years value)")
    args = parser.parse_args()
    if args.action == "soil":
        download_soil(args.output)
        return
    if args.action == "inventory":
        inventory(args.start, args.end, args.output)
        return
    if args.month is not None and len(args.years or ()) != 1:
        parser.error("--month requires a single --years value")
    years = args.years or YEARS
    if args.action == "gee":
        earth_engine(args.project, years, args.month)
    else:
        earth_search(args.output, years, args.resolution, args.per_tile, args.month)


if __name__ == "__main__":
    main()
