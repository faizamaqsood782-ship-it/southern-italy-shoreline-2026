"""Set up the 2026 Sentinel-2 shoreline run for the coasts of southern Italy, Sicily and Sardinia.

One processing unit per coastal province (ISTAT 2026 boundaries). Where a province's coast falls
into parts more than GAP_M apart (for example Lampedusa or Pantelleria), each part becomes its own
unit, so that no composite grid spans open sea. For each unit this writes
    config/units/{stem}.yaml                      settings (shared ones from config/template.yaml)
    data/processed/study_area/{stem}_study_area.gpkg  municipalities, reference coastline, extent
and a table config/units/units.csv.

The tidal range for the uncertainty comes from the nearest ISPRA tide gauge
(tide_range_from_constituents.py, p95 daily range, 2001-2014).

Usage:
    python scripts/setup_units.py

It replaces the files in config/units/ and data/processed/study_area/.
"""
from __future__ import annotations

import copy
import json
import math
import re
import unicodedata
from pathlib import Path

import geopandas as gpd
import pandas as pd
import yaml
from shapely.geometry import Point, box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = ROOT / "data" / "raw" / "boundaries" / "istat_2026" / "Com01012026_g" / "Com01012026_g_WGS84.shp"
PROVINCES = ROOT / "data" / "raw" / "boundaries" / "istat_2026" / "ProvCM01012026_g" / "ProvCM01012026_g_WGS84.shp"
TEMPLATE = ROOT / "config" / "template.yaml"
OUT_CFG = ROOT / "config" / "units"
OUT_AREA = ROOT / "data" / "processed" / "study_area"
TIDE_DIR = ROOT / "data" / "processed" / "tide"

REGIONS = {13: "Abruzzo", 14: "Molise", 15: "Campania", 16: "Puglia", 17: "Basilicata",
           18: "Calabria", 19: "Sicilia", 20: "Sardegna"}
YEAR = 2026
MIN_COAST_M = 100.0
GAP_M = 15_000.0
GRID_M = 30
BUFFER_M = 3000

# ISPRA RMN gauges (approximate harbour positions, lon/lat).
GAUGES = {
    "San Benedetto": (13.89, 42.95), "Ortona": (14.415, 42.355), "Tremiti": (15.505, 42.122),
    "Vieste": (16.177, 41.888), "Bari": (16.866, 41.14), "Otranto": (18.497, 40.147),
    "Taranto": (17.223, 40.475), "Crotone": (17.137, 39.081), "Reggio Calabria": (15.65, 38.12),
    "Messina": (15.565, 38.196), "Catania": (15.093, 37.498), "Palinuro": (15.273, 40.03),
    "Salerno": (14.75, 40.676), "Napoli": (14.27, 40.84), "Gaeta": (13.57, 41.21),
    "Palermo": (13.37, 38.12), "PortoEmpedocle": (13.527, 37.285), "Sciacca": (13.08, 37.502),
    "Lampedusa": (12.60, 35.50), "Ginostra": (15.19, 38.78), "Strombolicchio": (15.25, 38.82),
    "Cagliari": (9.11, 39.21), "Carloforte": (8.31, 39.147), "Porto Torres": (8.40, 40.84),
}


def slug(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def snapped(bounds, buffer_m):
    w, s, e, n = bounds
    return (math.floor((w - buffer_m) / GRID_M) * GRID_M, math.floor((s - buffer_m) / GRID_M) * GRID_M,
            math.ceil((e + buffer_m) / GRID_M) * GRID_M, math.ceil((n + buffer_m) / GRID_M) * GRID_M)


def tidal_range(station: str) -> float | None:
    path = TIDE_DIR / f"{station.lower().replace(' ', '_')}_tide_summary.json"
    if not path.exists():
        return None
    return float(json.loads(path.read_text(encoding="utf-8"))["design_range_m"])


def main() -> None:
    template = yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))
    italy = gpd.read_file(BOUNDARY).to_crs("EPSG:32633")
    italy["geometry"] = italy.geometry.make_valid()
    print(f"{len(italy)} municipalities; building the national coastline ...", flush=True)
    edge = unary_union(italy.geometry.values).boundary
    south = italy[italy["COD_REG"].astype(int).isin(REGIONS)].copy()
    south["coast_geom"] = south.geometry.boundary.intersection(edge)
    south["coast_km"] = south["coast_geom"].length / 1000
    coastal = south[south["coast_km"] * 1000 > MIN_COAST_M].copy()
    gauges = gpd.GeoSeries([Point(xy) for xy in GAUGES.values()], index=list(GAUGES), crs="EPSG:4326")

    provinces = gpd.read_file(PROVINCES, ignore_geometry=True)
    names = dict(zip(provinces["COD_UTS"].astype(int), provinces["DEN_UTS"]))
    OUT_CFG.mkdir(parents=True, exist_ok=True)
    for old in OUT_CFG.glob("s26_*.yaml"):
        old.unlink()
    for old in OUT_AREA.glob("s26_*_study_area.gpkg"):
        old.unlink()
    rows, used = [], set()
    for uts, group in coastal.groupby("COD_UTS"):
        region = REGIONS[int(group["COD_REG"].iloc[0])]
        crs = "EPSG:32632" if region == "Sardegna" else "EPSG:32633"
        province = names[int(uts)]
        group = group.to_crs(crs)
        group["coast_geom"] = gpd.GeoSeries(group["coast_geom"], crs="EPSG:32633").to_crs(crs)
        parts = list(unary_union(group["coast_geom"].values).buffer(GAP_M / 2).geoms) \
            if unary_union(group["coast_geom"].values).buffer(GAP_M / 2).geom_type == "MultiPolygon" \
            else [unary_union(group["coast_geom"].values).buffer(GAP_M / 2)]
        parts.sort(key=lambda p: -group["coast_geom"].intersection(p).length.sum())
        for k, part in enumerate(parts):
            members = group[group["coast_geom"].intersects(part)].copy()
            members["coast_geom"] = members["coast_geom"].intersection(part)
            members = members[members["coast_geom"].length > MIN_COAST_M]
            if members.empty:
                continue
            members["coast_km"] = members["coast_geom"].length / 1000
            name = slug(province) if k == 0 else f"{slug(province)}_{slug(members.sort_values('coast_km').iloc[-1]['COMUNE'])}"
            stem, n = f"s26_{name}", 2
            while stem in used:
                stem, n = f"s26_{name}_{n}", n + 1
            used.add(stem)
            coastline = gpd.GeoDataFrame(members[["PRO_COM", "COMUNE", "coast_km"]],
                                         geometry=members["coast_geom"], crs=crs)
            munis = gpd.GeoDataFrame(members[["PRO_COM", "COMUNE", "coast_km"]], geometry=members.geometry, crs=crs)
            extent = snapped(tuple(coastline.total_bounds), BUFFER_M)
            gpkg = OUT_AREA / f"{stem}_study_area.gpkg"
            gpkg.unlink(missing_ok=True)
            munis.to_file(gpkg, layer="municipalities", driver="GPKG")
            coastline.to_file(gpkg, layer="reference_coastline", driver="GPKG")
            gpd.GeoDataFrame({"name": [stem]}, geometry=[box(*extent)], crs=crs).to_file(
                gpkg, layer="processing_extent", driver="GPKG")

            line = coastline.geometry.union_all()
            g_local = gauges.to_crs(crs)
            usable = [s for s in GAUGES if tidal_range(s) is not None]
            station = min(usable, key=lambda s: g_local[s].distance(line))
            gauge_km = g_local[station].distance(line) / 1000

            cfg = {k2: copy.deepcopy(template[k2]) for k2 in
                   ("shoreline_extraction", "sentinel2", "uncertainty")}
            cfg["study"] = {"name": f"{province} ({region})" if k == 0 else f"{province}: {members.sort_values('coast_km').iloc[-1]['COMUNE']} ({region})",
                            "region": region, "province": province, "tide_station": station,
                            "metropolitan_or_province_code": int(uts), "crs": crs,
                            "processing_buffer_m": BUFFER_M,
                            "municipalities": sorted(members["COMUNE"].tolist())}
            cfg["sentinel2"]["years"] = [YEAR]
            cfg["sentinel2"]["pixel_error_m"] = 12.0
            cfg["uncertainty"]["tidal_range_m"] = round(tidal_range(station), 3)
            cfg["uncertainty"]["tidal_range_source"] = (f"ISPRA harmonic constituents, {station}, 2001-2014, "
                                                        "95th percentile of daily range (nearest gauge)")
            cfg["uncertainty"]["pixel_error_source"] = "Sentinel-2 Canny-Otsu spread measured at the checkpoints in Puglia; not checked elsewhere"
            cfg["uncertainty"]["pixel_error_m"] = 12.0
            cfg = {key: cfg[key] for key in ("study", "sentinel2", "shoreline_extraction", "uncertainty")}
            (OUT_CFG / f"{stem}.yaml").write_text(
                f"# 2026 shoreline run, southern Italy. Generated by scripts/setup_units.py.\n"
                + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
            w, s, e, n = extent
            rows.append({"stem": stem, "region": region, "province": province, "uts": int(uts), "crs": crs,
                         "municipalities": len(members), "coast_km": round(coastline.geometry.length.sum() / 1000, 1),
                         "width_km": round((e - w) / 1000, 1), "height_km": round((n - s) / 1000, 1),
                         "tide_station": station, "gauge_km": round(gauge_km, 1)})
    table = pd.DataFrame(rows).sort_values(["region", "stem"])
    table.to_csv(OUT_CFG / "units.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.to_string(index=False))
    print(table.groupby("region")["coast_km"].sum().round(0).to_string())
    print(f"Total {table['coast_km'].sum():.0f} km in {len(table)} units")


if __name__ == "__main__":
    main()
