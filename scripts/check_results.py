"""Check the delivered files: validity, duplicates between units, coast without a line, attributes."""
from pathlib import Path
import geopandas as gpd, numpy as np, pandas as pd, shapely
from shoreline_functions import points_along as pts
R = Path(__file__).resolve().parents[1]; F = R/"results"
g = gpd.read_file(F/"shorelines_2026_southern_italy.gpkg").to_crs(3035); sh = gpd.read_file(next((F/"shapefile").glob("*.shp")))
print("records", len(g), "units", g.unit.nunique(), "| shapefile records", len(sh), sh.crs.to_string(), "| invalid", int((~g.is_valid).sum()), "empty", int(g.is_empty.sum()), "| images to", g.images_to.min(), g.images_to.max())
print("blank attributes:", {c: int(g[c].isna().sum()) for c in g.columns if g[c].isna().any()}); print(g[g.quality=="check"][["unit","note","shoreline_km"]].to_string(index=False))
u = g.dissolve("unit"); geo = {k: v for k, v in zip(u.index, u.geometry)}; tree = shapely.STRtree(list(geo.values())); names = list(geo); dup = []
for i, k in enumerate(names):
    p = pts(geo[k])
    for j in tree.query(geo[k]):
        if j != i:
            d = (shapely.distance(p, geo[names[j]]) < 5).sum()*25/1000
            if d > 0.05: dup.append((k, names[j], round(d,2)))
print("drawn twice (km, each side):", round(sum(x[2] for x in dup)/2,2), dup[:6])
allg = shapely.union_all(list(geo.values())); shapely.prepare(allg); tot = miss = 0; worst = []
for c in sorted((R/"data/processed/study_area").glob("s26_*_study_area.gpkg")):
    p = pts(gpd.read_file(c, layer="reference_coastline").to_crs(3035).geometry.union_all()); d = shapely.distance(p, allg) > 250; tot += len(p); miss += d.sum(); worst.append((c.stem[4:-11], round(d.sum()*.025,1)))
print(f"ISTAT coast {tot*.025:.0f} km, farther than 250 m from any line: {miss*.025:.1f} km ({100*miss/tot:.2f}%)", sorted(worst, key=lambda x: -x[1])[:8])
for f in sorted(F.glob("*/*.gpkg")): q = gpd.read_file(f); print(f.stem, q.crs.to_string(), len(q), round(q.length.sum()/1000,1), "km")
