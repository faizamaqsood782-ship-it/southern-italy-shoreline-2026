"""Further figures for the 2026 shoreline report: worked example, near-infrared check, accuracy, clear views, close-ups.

Usage:
    python scripts/report_figures_more.py [example] [check] [accuracy] [views] [regions]

Needs the composites (data/processed/composites_sentinel2/), except `accuracy`, which only needs
data/validation/checkpoint_errors.csv. `check` also needs lines extracted without the near-infrared
check in outputs/shorelines_without_nir_check/. Writes report/figures/.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import shapely
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from pyproj import Transformer
from rasterio.windows import from_bounds
from scipy import ndimage
from skimage.feature import canny

from report_figures import FIG, GRID, INK, INK2, ISTAT, LAND, LAND_FOCUS, LINE, ORDER, ROOT, plt, scalebar

HALO = [pe.withStroke(linewidth=3, foreground="black")]
FINAL, CHECKED, BEFORE = "#ffd400", "#ff4fd8", "#00e5ff"
TYPES = {"sandy": ("Sandy", "#257de0", "-"), "rocky": ("Rocky", "#f47230", "--"), "artificial": ("Artificial", "#4a3aa7", ":")}


def composite_path(stem: str):
    return ROOT / "data" / "processed" / "composites_sentinel2" / f"{stem}_sentinel2_2026.tif"


def study(stem: str) -> gpd.GeoDataFrame:
    return gpd.read_file(ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg", layer="reference_coastline")


def window(stem: str, x: float, y: float, half: float):
    """Bands of a square around (x, y), the map extent and the CRS."""
    with rasterio.open(composite_path(stem)) as src:
        win = from_bounds(x - half, y - half, x + half, y + half, src.transform)
        bands = {b: src.read(i + 1, window=win, boundless=True, fill_value=-32768).astype(float)
                 for i, b in enumerate(src.descriptions)}
        return bands, (x - half, x + half, y - half, y + half), src.crs


def false_colour(bands: dict) -> np.ndarray:
    rgb = np.stack([bands[b] for b in ("nir", "red", "green")], -1)
    bad = rgb[..., 0] < -1000
    rgb = np.clip(rgb / 3200, 0, 1) ** 0.8
    rgb[bad] = 1
    return rgb


def finish(ax, ext, title: str, bar: bool = True) -> None:
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_title(title, fontsize=8.5, loc="left")
    if bar:
        side = ext[1] - ext[0]
        length = 500 if side < 3600 else 1000 if side < 6500 else 2000
        bx, by = ext[1] - side * 0.06 - length, ext[2] + side * 0.06
        ax.plot([bx, bx + length], [by, by], color="white", lw=2.5, path_effects=HALO)
        ax.text(bx + length / 2, by + side * 0.025, f"{length / 1000:g} km", color="white", ha="center", fontsize=8,
                path_effects=HALO)


def to_xy(stem: str, lat: float, lon: float):
    with rasterio.open(composite_path(stem)) as src:
        return Transformer.from_crs(4326, src.crs, always_xy=True).transform(lon, lat)


def final_lines() -> gpd.GeoDataFrame:
    return gpd.read_file(ROOT / "results" / "shorelines_2026_southern_italy.gpkg")


def draw_final(ax, final, stem, crs, width=1.3) -> None:
    line = final[final.unit == stem].to_crs(crs)
    for quality, colour in (("ok", FINAL), ("check", CHECKED)):
        if (line.quality == quality).any():
            line[line.quality == quality].plot(ax=ax, color=colour, linewidth=width)


def example() -> None:
    """The six steps on a real beach (Lamezia Terme), where the near-infrared check matters."""
    from extract_2026 import DARK_WATER_NIR, MAX_WATER_NIR, THRESHOLD_ZONE_M
    from shoreline_functions import read_composite
    stem = "s26_catanzaro_lamezia_terme"
    x, y = to_xy(stem, 38.915, 16.215)
    bands, ext, crs = window(stem, x, y, 900)
    final = final_lines()
    row = final[final.unit == stem].iloc[0]
    index, valid, _, profile = read_composite(composite_path(stem))
    zone = rasterio.features.geometry_mask([study(stem).geometry.union_all().buffer(THRESHOLD_ZONE_M)], valid.shape,
                                           profile["transform"], invert=True)
    edges = canny(index, sigma=1.0, low_threshold=0.90, high_threshold=0.95, use_quantiles=True, mask=valid)
    values = index[ndimage.binary_dilation(edges, iterations=1) & valid & zone]
    ndwi = (bands["green"] - bands["nir"]) / (bands["green"] + bands["nir"])
    water = ((ndwi > row.threshold) & (bands["nir"] <= MAX_WATER_NIR)) | (bands["nir"] <= DARK_WATER_NIR)
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.9), gridspec_kw=dict(left=0.02, right=0.98, top=0.95, bottom=0.07, wspace=0.08, hspace=0.34))
    a = axes.ravel()
    a[0].imshow(false_colour(bands), extent=ext); finish(a[0], ext, "(a) 2026 composite")
    im = a[1].imshow(ndwi, extent=ext, cmap="BrBG", norm=TwoSlopeNorm(0, -0.8, 0.8)); finish(a[1], ext, "(b) Water index (NDWI)")
    fig.colorbar(im, cax=a[1].inset_axes([0.1, -0.08, 0.8, 0.04]), orientation="horizontal", ticks=[-0.8, 0, 0.8]).ax.tick_params(labelsize=7)
    a[2].hist(values, bins=60, color="#9c9c9c")
    a[2].axvline(row.thr_otsu, color=INK2, lw=1.2, ls="--"); a[2].axvline(row.threshold, color=LINE, lw=1.8)
    top = a[2].get_ylim()[1]; a[2].set_ylim(0, top * 1.28)
    a[2].text(row.thr_otsu - 0.03, top * 1.23, f"automatic\n{row.thr_otsu:.2f}".replace("-", "−"), fontsize=7, ha="right", va="top", color=INK2)
    a[2].text(row.threshold + 0.03, top * 1.23, f"used\n{row.threshold:.2f}", fontsize=7, ha="left", va="top", color=INK)
    a[2].set_xlabel("NDWI of the edge pixels", fontsize=7.5); a[2].set_yticks([]); a[2].tick_params(labelsize=7)
    a[2].set_title("(c) Threshold", fontsize=8.5, loc="left")
    for side in ("top", "right", "left"):
        a[2].spines[side].set_visible(False)
    im = a[3].imshow(bands["nir"] / 10000, extent=ext, cmap="gray", vmin=0, vmax=0.45)
    a[3].contour(np.linspace(ext[0], ext[1], ndwi.shape[1]), np.linspace(ext[3], ext[2], ndwi.shape[0]), bands["nir"] / 10000,
                 levels=[MAX_WATER_NIR / 10000], colors=[BEFORE], linewidths=1)
    finish(a[3], ext, "(d) Near infrared")
    fig.colorbar(im, cax=a[3].inset_axes([0.1, -0.08, 0.8, 0.04]), orientation="horizontal", ticks=[0, 0.15, 0.45]).ax.tick_params(labelsize=7)
    a[4].imshow(water, extent=ext, cmap=ListedColormap([LAND_FOCUS, "#9ec5f4"]), vmin=0, vmax=1); finish(a[4], ext, "(e) Land–sea map")
    a[4].text(0.25, 0.3, "sea", transform=a[4].transAxes, fontsize=9, color=INK, ha="center")
    a[4].text(0.82, 0.6, "land", transform=a[4].transAxes, fontsize=9, color=INK, ha="center")
    a[5].imshow(false_colour(bands), extent=ext); draw_final(a[5], final, stem, crs, 1.6); finish(a[5], ext, "(f) 2026 shoreline")
    fig.savefig(FIG / "fig06_example.png", dpi=220); plt.close(fig)
    print("example: threshold", row.threshold, "otsu", row.thr_otsu, "edge pixels", len(values))


CHECK_UNITS = [("s26_catanzaro_lamezia_terme", "Lamezia Terme (Calabria)"), ("s26_reggio_calabria", "Reggio Calabria province"),
               ("s26_messina", "Messina province (Sicilia)"), ("s26_catania", "Catania province (Sicilia)")]


def check() -> None:
    """Where the line moved most along beaches when the lower limit and the near-infrared check were added."""
    final = final_lines()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.95))
    for ax, letter, (stem, name) in zip(axes.ravel(), "abcd", CHECK_UNITS):
        before = gpd.read_file(ROOT / "outputs" / "shorelines_without_nir_check" / f"{stem}_shoreline_2026.gpkg")
        crs = before.crs
        now = final[final.unit == stem].to_crs(crs).geometry.union_all()
        line = before.geometry.iloc[0]
        pts = np.concatenate([shapely.line_interpolate_point(p, np.arange(0, p.length, 25.0)) for p in shapely.get_parts(line)])
        d = shapely.distance(pts, now)
        t = pd.DataFrame({"x": shapely.get_x(pts), "y": shapely.get_y(pts), "d": d})
        cells = t.assign(i=(t.x // 1200), j=(t.y // 1200)).groupby(["i", "j"]).agg(
            n=("d", "size"), x=("x", "median"), y=("y", "median"), med=("d", "median"), p90=("d", lambda v: v.quantile(.9)))
        cells = cells[(cells.n.between(40, 75)) & (cells.med.between(25, 90)) & (cells.p90 < 130)].sort_values("med", ascending=False)
        print(stem, "share of earlier line more than 20 m from the final one: %.0f%%" % (100 * (d > 20).mean()))
        print(cells.head(4).round(0).to_string())
        c = cells.iloc[0]
        bands, ext, _ = window(stem, c.x, c.y, 500)
        ax.imshow(false_colour(bands), extent=ext)
        before.plot(ax=ax, color=BEFORE, linewidth=1.5, linestyle=(0, (4, 2))); draw_final(ax, final, stem, crs, 1.8)
        finish(ax, ext, f"({letter}) {name}", bar=False)
        ax.plot([ext[1] - 260, ext[1] - 60], [ext[2] + 60] * 2, color="white", lw=2.5, path_effects=HALO)
        ax.text(ext[1] - 160, ext[2] + 85, "200 m", color="white", ha="center", fontsize=8, path_effects=HALO)
    fig.legend(handles=[Line2D([], [], color=FINAL, lw=2, label="2026 shoreline (final)"),
                        Line2D([], [], color=BEFORE, lw=2, ls=(0, (4, 2)), label="without the near-infrared check")],
               loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.8); fig.savefig(FIG / "fig07_nir_check.png", dpi=220); plt.close(fig)


def accuracy() -> None:
    e = pd.read_csv(ROOT / "data" / "validation" / "checkpoint_errors.csv").dropna(subset=["error_m"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.5))
    rng = np.random.default_rng(1)
    lim = 60
    for i, (key, (label, colour, dash)) in enumerate(TYPES.items()):
        v = e[e.coast_type == key].error_m.to_numpy()
        inside = np.abs(v) <= lim
        ax.scatter(i + rng.uniform(-0.2, 0.2, inside.sum()), v[inside], s=9, color=colour, alpha=0.45, linewidths=0)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2)
        ax.add_patch(plt.Rectangle((i - 0.3, q1), 0.6, q3 - q1, fill=False, edgecolor=INK, lw=1))
        ax.text(i, lim + 3, f"{(~inside).sum()} beyond ±{lim} m", ha="center", fontsize=7, color=INK2)
        a = np.sort(np.abs(v))
        bx.plot(np.r_[0, a], np.r_[0, 100 * np.arange(1, len(a) + 1) / len(a)], color=colour, lw=2, ls=dash, label=label)
        print(key, len(v), "MAE %.1f median %.1f bias %.1f within10 %.0f%% within20 %.0f%%" % (
            np.abs(v).mean(), np.median(np.abs(v)), v.mean(), 100 * (np.abs(v) <= 10).mean(), 100 * (np.abs(v) <= 20).mean()))
    v = e.error_m; print("all", len(v), "median", round(v.abs().median(), 1), "within10", round(100 * (v.abs() <= 10).mean()), "within20", round(100 * (v.abs() <= 20).mean()))
    ax.axhline(0, color=INK2, lw=0.8); ax.set_ylim(-lim, lim + 12); ax.set_xticks(range(3), [t[0] for t in TYPES.values()])
    ax.set_ylabel("Distance from the orthophoto waterline (m)\nlandward  ←   → seaward", fontsize=8)
    ax.set_title("(a) Error of each checkpoint", loc="left", fontsize=9)
    bx.axvline(10, color=INK2, lw=0.8, ls=(0, (2, 2))); bx.text(10.7, 4, "1 pixel (10 m)", fontsize=7.5, color=INK2)
    bx.set_xlim(0, 60); bx.set_ylim(0, 100); bx.set_xlabel("Absolute error (m)"); bx.set_ylabel("Checkpoints within this error (%)")
    bx.legend(frameon=False, loc="lower right", fontsize=8, handlelength=3); bx.set_title("(b) Share of checkpoints", loc="left", fontsize=9)
    for q in (ax, bx):
        q.grid(axis="y", color=GRID, lw=0.6); q.set_axisbelow(True)
        for side in ("top", "right"):
            q.spines[side].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig08_accuracy.pdf"); plt.close(fig)


def unit_views(stem: str) -> pd.DataFrame:
    """Median number of clear views on a 30 m square, every 250 m along the ISTAT coast.
    A pass seen in two overlapping image tiles counts twice."""
    with rasterio.open(composite_path(stem)) as src:
        clear = ndimage.median_filter(src.read(list(src.descriptions).index("clear_obs") + 1), 3)
        transform, crs = src.transform, src.crs
    coast = shapely.line_merge(study(stem).to_crs(crs).geometry.union_all())
    pts = np.concatenate([shapely.line_interpolate_point(p, np.arange(0, p.length, 250.0)) for p in shapely.get_parts(coast)])
    x, y = shapely.get_x(pts), shapely.get_y(pts)
    r, c = ((y - transform.f) / transform.e).astype(int), ((x - transform.c) / transform.a).astype(int)
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x, y)
    return pd.DataFrame({"unit": stem, "lon": lon, "lat": lat, "views": clear[r, c]})


def views() -> None:
    stems = pd.read_csv(ROOT / "config" / "units" / "units.csv").stem
    with ProcessPoolExecutor(4) as pool:
        t = pd.concat(pool.map(unit_views, stems), ignore_index=True)
    print("clear views along the coast:", t.views.describe(percentiles=[.01, .05, .5, .95]).round(0).to_dict())
    print(t.groupby("unit").views.median().sort_values().iloc[[0, 1, 2, -3, -2, -1]].to_string())
    regions = gpd.read_file(ISTAT / "Reg01012026_g" / "Reg01012026_g_WGS84.shp").to_crs(4326)
    ramp = ListedColormap(["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"])
    steps = [0, 50, 75, 100, 200, 9999]
    cls = np.clip(np.digitize(t.views, steps) - 1, 0, 4)
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    regions.plot(ax=ax, color=LAND, edgecolor="white", linewidth=0.6)
    regions[regions.DEN_REG.isin(ORDER)].plot(ax=ax, color="#dedede", edgecolor="white", linewidth=0.8)
    order = np.argsort(-t.views.to_numpy())
    ax.scatter(t.lon.to_numpy()[order], t.lat.to_numpy()[order], c=ramp(cls[order]), s=5, linewidths=0)
    ax.set_xlim(7.9, 18.8); ax.set_ylim(35.3, 43.2); ax.set_aspect(1 / np.cos(np.radians(39.5))); ax.set_axis_off()
    scalebar(ax, 100, 8.3, 35.7, 36)
    share = [100 * (cls == k).mean() for k in range(5)]
    labels = ["fewer than 50", "50–74", "75–99", "100–199", "200 or more"]
    ax.legend(handles=[Line2D([], [], color=ramp(k), lw=5, label=f"{labels[k]}  ({share[k]:.0f} % of the coast)") for k in range(5)],
              title="Cloud-free views in 2026", loc="lower left", bbox_to_anchor=(-0.02, 0.1), frameon=False, fontsize=8, title_fontsize=8.5, alignment="left")
    fig.tight_layout(); fig.savefig(FIG / "fig09_clear_views.png", dpi=250); plt.close(fig)


REGION_CLOSEUPS = [("s26_pescara", 42.467, 14.230, 1600, "(a) Abruzzo: Pescara, river and harbour"),
                   ("s26_campobasso", 42.003, 14.998, 1300, "(b) Molise: Termoli, headland and harbour"),
                   ("s26_foggia_isole_tremiti", 42.120, 15.503, 1900, "(c) Puglia: Tremiti islands"),
                   ("s26_matera", 40.353, 16.822, 1600, "(d) Basilicata: Metaponto, Ionian coast"),
                   ("s26_crotone", 39.083, 17.130, 1700, "(e) Calabria: Crotone, port and headland"),
                   ("s26_napoli", 40.551, 14.232, 3300, "(f) Campania: Capri, high cliffs"),
                   ("s26_messina_lipari", 38.793, 15.213, 2900, "(g) Sicilia: Stromboli, dark volcanic coast"),
                   ("s26_gallura_nord_est_sardegna", 41.215, 9.400, 3300, "(h) Sardegna: La Maddalena, islands")]


def regions() -> None:
    final = final_lines()
    for part, panels in (("a", REGION_CLOSEUPS[:4]), ("b", REGION_CLOSEUPS[4:])):
        regions_page(final, part, panels)


def regions_page(final, part, panels) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.95))
    for ax, (stem, lat, lon, half, title) in zip(axes.ravel(), panels):
        x, y = to_xy(stem, lat, lon)
        bands, ext, crs = window(stem, x, y, half)
        ax.imshow(false_colour(bands), extent=ext)
        study(stem).to_crs(crs).plot(ax=ax, color="white", linewidth=1.0, linestyle=(0, (3, 2)))
        draw_final(ax, final, stem, crs); finish(ax, ext, title)
    fig.legend(handles=[Line2D([], [], color=FINAL, lw=2, label="2026 shoreline (this work)"),
                        Line2D([], [], color="#666666", lw=1.2, ls=(0, (3, 2)), label="ISTAT coastline (reference)")],
               loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.8); fig.savefig(FIG / f"fig10{part}_regions.png", dpi=220); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["example", "check", "accuracy", "views", "regions"]:
        globals()[name]()
