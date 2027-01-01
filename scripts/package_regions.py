"""Merge the unit shorelines into one file per region, plus KML, a summary table and quick-look maps.

Usage:
    python scripts/package_regions.py

Outputs (results/):
    shorelines_2026_southern_italy.gpkg       all units, EPSG:4326, layer shorelines
    {Region}/{region}_shoreline_2026.gpkg     units of the region, in its UTM zone
    {Region}/{region}_shoreline_2026.kml      for Google Earth
    {Region}/{region}_shoreline_2026.png      quick-look map
    summary_by_unit.csv, summary_by_region.csv
"""
from __future__ import annotations

import shutil
from concurrent.futures import ProcessPoolExecutor

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiLineString, box

ROOT = Path(__file__).resolve().parents[1]
YEAR = 2026
# Stretches seen on the images where the line is not a reliable open-sea shoreline: (x, y, half width m, reason).
CHECK = {
    "s26_trapani": [(275172, 4197237, 1400, "salt pans: line follows basin walls"),
                    (278500, 4193800, 1300, "salt pans: line follows basin walls"),
                    (276700, 4197700, 900, "shallow lagoon flat"),
                    (277000, 4198950, 600, "salt pans: line follows basin walls"),
                    (274900, 4195100, 750, "salt pans: line follows basin walls"),
                    (274900, 4193500, 750, "salt pans: line follows basin walls"),
                    (280650, 4207350, 900, "salt pans: line follows basin walls")],
}


def coast(stem: str, crs) -> shapely.Geometry:
    path = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    return gpd.read_file(path, layer="reference_coastline").to_crs(crs).geometry.union_all()


def own_part(stem: str) -> gpd.GeoDataFrame:
    """The unit's line without the stretches nearer to another unit's ISTAT coast (drawn twice at province
    borders), split into quality 'ok' and 'check'."""
    units = pd.read_csv(ROOT / "config" / "units" / "units.csv").stem
    gdf = gpd.read_file(ROOT / "outputs" / "shorelines" / f"{stem}_shoreline_{YEAR}.gpkg", layer="shoreline")
    line, crs = gdf.geometry.iloc[0], gdf.crs
    own = coast(stem, crs)
    reach = line.buffer(1).envelope.buffer(2000)
    others = [c for c in (coast(u, crs) for u in units if u != stem) if c.intersects(reach)]
    zones = [(box(x - h, y - h, x + h, y + h), why) for x, y, h, why in CHECK.get(stem, [])]
    parts: dict[str, list] = {"": []}
    for piece in shapely.get_parts(line):
        xy = shapely.get_coordinates(piece)
        mid = shapely.points((xy[1:] + xy[:-1]) / 2)
        keep = np.ones(len(mid), bool)
        if others:
            near = np.min([shapely.distance(mid, o) for o in others], axis=0)
            keep = shapely.distance(mid, own) <= near
        label = np.where(keep, "", "drop").astype(object)
        for zone, why in zones:
            label[keep & shapely.contains(zone, mid)] = why
        cuts = np.flatnonzero(label[1:] != label[:-1]) + 1
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(label)]):
            if label[a] != "drop":
                parts.setdefault(label[a], []).append(shapely.LineString(xy[a:b + 1]))
    rows = []
    for why, lines in parts.items():
        if lines:
            geom = MultiLineString(lines)
            rows.append({**gdf.iloc[0].drop("geometry").to_dict(), "shoreline_km": round(geom.length / 1000, 1),
                         "pieces": len(lines), "quality": "check" if why else "ok", "note": why, "geometry": geom})
    return gpd.GeoDataFrame(rows, crs=crs)


def main() -> None:
    units = pd.read_csv(ROOT / "config" / "units" / "units.csv")
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    stems = []
    for row in units.itertuples():
        path = ROOT / "outputs" / "shorelines" / f"{row.stem}_shoreline_{YEAR}.gpkg"
        if not path.exists():
            missing.append(row.stem)
            continue
        stems.append(row.stem)
    with ProcessPoolExecutor(6) as pool:
        frames = list(pool.map(own_part, stems))
    if missing:
        print(f"Missing units ({len(missing)}): {', '.join(missing)}")
    table = pd.concat([f.drop(columns="geometry") for f in frames], ignore_index=True)
    table.to_csv(out / "summary_by_unit.csv", index=False)

    everything = pd.concat([f.to_crs("EPSG:4326") for f in frames], ignore_index=True)
    everything = gpd.GeoDataFrame(everything, geometry="geometry", crs="EPSG:4326")
    target = out / f"shorelines_{YEAR}_southern_italy.gpkg"
    target.unlink(missing_ok=True)
    everything.to_file(target, layer="shorelines", driver="GPKG")

    shp = out / "shapefile"
    shutil.rmtree(shp, ignore_errors=True)
    shp.mkdir()
    everything.rename(columns={"images_from": "from", "images_to": "to", "shoreline_km": "shore_km", "istat_coast_km": "istat_km",
                               "coverage_pct": "cover_pct", "few_views_coast_km": "fewview_km", "tide_station": "tide_stat",
                               "tidal_range_m": "tide_m", "thr_zone_m": "thr_zone"}).to_file(shp / f"shorelines_{YEAR}_southern_italy.shp", encoding="utf-8")

    regions = []
    units_only = table.drop_duplicates("unit").drop(columns="shoreline_km").merge(
        table.groupby("unit").shoreline_km.sum().reset_index(), on="unit")
    for region, part in units_only.groupby("region"):
        members = [f for f in frames if f["region"].iloc[0] == region]
        crs = members[0].crs
        gdf = gpd.GeoDataFrame(pd.concat([m.to_crs(crs) for m in members], ignore_index=True), crs=crs)
        folder = out / region
        folder.mkdir(exist_ok=True)
        stem = f"{region.lower()}_shoreline_{YEAR}"
        (folder / f"{stem}.gpkg").unlink(missing_ok=True)
        gdf.to_file(folder / f"{stem}.gpkg", layer="shoreline", driver="GPKG")
        # The KML driver maps only Name and Description reliably: put everything readable there.
        kml = gdf.to_crs("EPSG:4326")
        kml = gpd.GeoDataFrame({
            "Name": kml["name"],
            "Description": [f"2026 shoreline, Sentinel-2 L2A, Canny-Otsu. Images {a} to {b} ({n} scenes). "
                            f"Uncertainty about {u:.0f} m." + (f" CHECK: {w}." if w else "")
                            for a, b, n, u, w in zip(kml.images_from, kml.images_to, kml.scenes, kml.uncert_m, kml.note)]},
            geometry=kml.geometry, crs="EPSG:4326")
        (folder / f"{stem}.kml").unlink(missing_ok=True)
        kml.to_file(folder / f"{stem}.kml", driver="KML")

        fig, ax = plt.subplots(figsize=(9, 9), dpi=150)
        for unit in members:
            ref = gpd.read_file(ROOT / "data" / "processed" / "study_area" / f"{unit['unit'].iloc[0]}_study_area.gpkg",
                                layer="reference_coastline").to_crs(crs)
            ref.plot(ax=ax, color="#bbbbbb", linewidth=2.5)
        gdf.plot(ax=ax, color="#b00020", linewidth=0.6)
        ax.set_title(f"{region}: 2026 shoreline (red, Sentinel-2, Canny-Otsu) over the ISTAT coastline (grey)")
        ax.set_aspect("equal")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(folder / f"{stem}.png")
        plt.close(fig)

        regions.append({"region": region, "units": len(part), "istat_coast_km": part["istat_coast_km"].sum(),
                        "shoreline_km": part["shoreline_km"].sum(),
                        "coverage_pct": round((part["coverage_pct"] * part["istat_coast_km"]).sum()
                                              / part["istat_coast_km"].sum(), 1),
                        "scenes_min": part["scenes"].min(), "scenes_max": part["scenes"].max(),
                        "images_to_min": part["images_to"].min(), "images_to_max": part["images_to"].max(),
                        "uncert_m_min": part["uncert_m"].min(), "uncert_m_max": part["uncert_m"].max()})
    summary = pd.DataFrame(regions)
    summary.to_csv(out / "summary_by_region.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
