"""Extract the 2026 shoreline of one unit from its Sentinel-2 annual composite.

  1. NDWI from the median composite.
  2. Canny-Otsu threshold from the edges near the ISTAT coast (within 200 m; 1000 m in mainland Puglia, where
     this was more accurate at the checkpoints), never below 0.
  3. Water: NDWI above the threshold and near infrared not bright (MAX_WATER_NIR), or near infrared very dark
     (DARK_WATER_NIR). Without this check grey sand is classed as water and the line runs behind wide beaches.
  4. Sea: water bodies of at least MIN_SEA_KM2 lying mostly outside ISTAT land, plus the largest one.
  5. Land: bodies of at least MIN_LAND_KM2, and islets of at least MIN_ISLET_KM2 lying on ISTAT land.
  6. Sub-pixel contour between land and sea, within `zone_buffer_m` of the ISTAT coast, where the composite has at
     least `min_clear_views` cloud-free views. Pieces shorter than `min_piece_m`, or with a median distance from
     the ISTAT coast above 450 m, are dropped.

Usage:
    python scripts/extract_2026.py --config config/units/s26_bari.yaml [--out outputs]

Outputs (in --out):
    shorelines/{stem}_shoreline_2026.gpkg  (layer shoreline, one feature)
    water_maps/{stem}_canny_otsu_2026.tif
    prints one summary line as JSON
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
import yaml
from scipy import ndimage
from shapely.geometry import shape
from shapely.ops import unary_union

from shoreline_functions import NODATA, canny_otsu, clip_lines, contour_lines, drop_far_pieces, read_composite

ROOT = Path(__file__).resolve().parents[1]
YEAR = 2026
MIN_LAND_KM2 = 0.1  # 1000 pixels: islets such as Vivara, Nisida, the Tremiti and Maddalena islets; far above boats
MIN_ISLET_KM2 = 0.02  # smaller land bodies kept only on ISTAT land, so islets count but detached breakwaters do not
MIN_NDWI = 0.0
DARK_WATER_NIR = 400  # darker than this is water whatever its NDWI: very dark harbour and lagoon water has NDWI below 0
# Islets cut from their causeway and missing from the generalised ISTAT land, kept by hand (x, y in the unit's CRS).
KEEP_ISLETS = {"s26_brindisi": [(753643, 4504734), (751000, 4504930)]}
MAX_WATER_NIR = 1500  # reflectance x 10000; open water is far darker, sand brighter
COVERAGE_M = 250.0
# Edges within this distance of the ISTAT coast set the threshold. A 1000 m strip gave thresholds near -0.3 on
# built-up and volcanic coasts (Napoli, Catania), where dark land then joined the sea; at 200 m the land/sea
# boundary dominates the edges.
THRESHOLD_ZONE_M = 200.0
# At the 350 checkpoints, all in these units, 1000 m was more accurate on every coast type.
WIDE_ZONE_M = 1000.0
WIDE_ZONE_UNITS = {"s26_foggia", "s26_barletta_andria_trani", "s26_bari", "s26_brindisi", "s26_lecce",
                    "s26_taranto"}
MIN_SEA_KM2 = 1.0
ISTAT_LAND = ROOT / "data" / "raw" / "boundaries" / "istat_2026" / "Reg01012026_g" / "Reg01012026_g_WGS84.shp"


def istat_land_mask(shape_: tuple[int, int], transform, crs) -> np.ndarray:
    """Pixels inside ISTAT land (all of Italy, regional boundaries)."""
    land = gpd.read_file(ISTAT_LAND).to_crs(crs)
    return rasterio.features.geometry_mask(land.geometry, shape_, transform, invert=True)


def sea_water(water: np.ndarray, istat_land: np.ndarray, pixel_m: float) -> np.ndarray:
    """Water bodies that are mostly outside ISTAT land: the open sea, also where it falls in separate
    groups of blocks (offshore islands), but not inland water or dark land classed as water.
    The largest water body is always kept."""
    components, n = ndimage.label(water == 1)
    if n == 0:
        return np.zeros(water.shape, dtype=bool)
    sizes = np.bincount(components.ravel())
    outside = np.bincount(components.ravel(), weights=(~istat_land).ravel().astype(float))
    sizes[0] = 0
    keep = (sizes * pixel_m * pixel_m / 1e6 >= MIN_SEA_KM2) & (outside > 0.5 * sizes)
    keep[sizes.argmax()] = True
    keep[0] = False
    return keep[components]


def land_bodies(water: np.ndarray, sea: np.ndarray, pixel_m: float, istat_land: np.ndarray | None = None) -> np.ndarray:
    """All land bodies of at least MIN_LAND_KM2 once only the sea counts as water."""
    land = (water != NODATA) & ~sea
    labels, n = ndimage.label(land)
    if n == 0:
        return np.zeros_like(land)
    sizes = np.bincount(labels.ravel()) * pixel_m * pixel_m / 1e6
    sizes[0] = 0
    keep = sizes >= MIN_LAND_KM2
    if istat_land is not None:
        on_land = np.bincount(labels.ravel(), weights=istat_land.ravel().astype(float)) * pixel_m * pixel_m / 1e6
        keep |= (sizes >= MIN_ISLET_KM2) & (on_land > 0.5 * sizes)
    return np.isin(labels, np.flatnonzero(keep))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs", help="output folder (for tests)")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, study, s2, u = args.config.stem, config["study"], config["sentinel2"], config["uncertainty"]
    s_cfg = config["shoreline_extraction"]
    crs = study["crs"]

    coast = gpd.read_file(ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg",
                          layer="reference_coastline")
    coast_geom = coast.geometry.union_all()
    zone = coast_geom.buffer(s_cfg["zone_buffer_m"])
    composite = ROOT / "data" / "processed" / "composites_sentinel2" / f"{stem}_sentinel2_{YEAR}.tif"
    index, valid, clear, profile = read_composite(composite)
    with rasterio.open(composite) as src:
        tags = src.tags()
    pixel = profile["transform"].a

    zone_px = rasterio.features.geometry_mask([zone], valid.shape, profile["transform"], invert=True)
    thr_zone_m = WIDE_ZONE_M if stem in WIDE_ZONE_UNITS else THRESHOLD_ZONE_M
    thr_px = rasterio.features.geometry_mask(
        [coast_geom.buffer(thr_zone_m)], valid.shape, profile["transform"], invert=True)
    _, otsu = canny_otsu(index, valid, region=thr_px)
    threshold = max(otsu, MIN_NDWI)
    with rasterio.open(composite) as src:
        nir = src.read(list(src.descriptions).index("nir") + 1)
    water = np.full(valid.shape, NODATA, dtype=np.uint8)
    water[valid] = (((index > threshold) & (nir <= MAX_WATER_NIR)) | (nir <= DARK_WATER_NIR))[valid]
    istat = istat_land_mask(valid.shape, profile["transform"], crs)
    sea = sea_water(water, istat, pixel)
    land = land_bodies(water, sea, pixel, istat)
    for x, y in KEEP_ISLETS.get(stem, []):
        row, col = rasterio.transform.rowcol(profile["transform"], x, y)
        bodies = ndimage.label((water != NODATA) & ~sea)[0]
        if not bodies[row, col]:
            raise ValueError(f"{stem}: no islet at {x}, {y}")
        land |= bodies == bodies[row, col]
    weak = ndimage.binary_dilation(clear < s2["min_clear_views"], iterations=1)
    usable = valid & ~weak
    lines = clip_lines(contour_lines(land, usable, profile["transform"]), zone, s_cfg["min_piece_m"])
    lines = drop_far_pieces(lines, coast_geom, s_cfg.get("max_piece_offset_m", 450.0))

    out_maps = args.out / "water_maps"
    out_maps.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_maps / f"{stem}_canny_otsu_{YEAR}.tif", "w",
                       **{**profile, "count": 1, "dtype": "uint8", "nodata": NODATA}) as dst:
        dst.write(water, 1)
        dst.update_tags(values="0=land,1=water,255=nodata", method="canny_otsu", threshold=f"{threshold:.4f}",
                        max_water_nir=MAX_WATER_NIR)

    tide_error = u["tidal_range_m"] / u["foreshore_slope"]
    uncert = float(np.sqrt(s2["georeferencing_error_m"] ** 2 + s2["pixel_error_m"] ** 2 + tide_error ** 2))
    covered = coast_geom.intersection(lines.buffer(COVERAGE_M)).length if not lines.is_empty else 0.0
    weak_km = 0.0
    if (weak & zone_px).any():
        polygons = [shape(g) for g, _ in rasterio.features.shapes(
            weak.astype(np.uint8), mask=weak & zone_px, transform=profile["transform"])]
        weak_km = coast_geom.intersection(unary_union(polygons)).length / 1000

    record = {"unit": stem, "region": study["region"], "province": study["province"], "name": study["name"],
              "year": YEAR, "sensor": "Sentinel-2 L2A", "method": "canny_otsu",
              "images_from": tags.get("first_image", ""), "images_to": tags.get("last_image", ""),
              "scenes": int(tags.get("scenes_used", 0)), "threshold": round(float(threshold), 4), "thr_otsu": round(float(otsu), 4),
              "thr_zone_m": int(thr_zone_m),
              "tide_station": study["tide_station"], "tidal_range_m": u["tidal_range_m"],
              "uncert_m": round(uncert, 1), "istat_coast_km": round(coast_geom.length / 1000, 1),
              "shoreline_km": round(lines.length / 1000, 1), "pieces": len(lines.geoms),
              "coverage_pct": round(100 * covered / coast_geom.length, 1),
              "few_views_coast_km": round(weak_km, 1)}
    out = args.out / "shorelines"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{stem}_shoreline_{YEAR}.gpkg"
    target.unlink(missing_ok=True)
    gpd.GeoDataFrame([{**record, "geometry": lines}], crs=crs).to_file(target, layer="shoreline", driver="GPKG")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
