"""Figures and tables for the 2026 shoreline report (report/).

Usage:
    python scripts/report_figures.py

Draws and measures the delivered lines (results/, without duplicates at province borders); coverage and gaps come
from outputs/shorelines/*.gpkg. Also reads the study areas, the composites and ISTAT boundaries.
Writes report/figures/*.pdf|png and report/tables/*.tex.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from pyproj import Transformer
from rasterio.windows import from_bounds
from shapely.geometry import box
import matplotlib.patches  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
FIG, TAB = OUT / "figures", OUT / "tables"
ISTAT = ROOT / "data" / "raw" / "boundaries" / "istat_2026"

LINE = "#257de0"      # 2026 shoreline (series 1)
GAP = "#f47230"       # ISTAT coast without a 2026 line (series 2)
LAND, LAND_FOCUS = "#ececec", "#d9d9d9"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
ORDER = ["Abruzzo", "Molise", "Puglia", "Basilicata", "Calabria", "Campania", "Sicilia", "Sardegna"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK})


def load_units() -> gpd.GeoDataFrame:
    rows = []
    final = gpd.read_file(ROOT / "results" / "shorelines_2026_southern_italy.gpkg")
    for path in sorted((ROOT / "outputs" / "shorelines").glob("*_shoreline_2026.gpkg")):
        g = gpd.read_file(path)
        stem = g["unit"].iloc[0]
        ref = gpd.read_file(ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg",
                            layer="reference_coastline").to_crs(g.crs).geometry.union_all()
        line = g.geometry.iloc[0]
        gap = ref if line.is_empty else ref.difference(line.buffer(250))
        own = final[final.unit == stem]
        rows.append({**g.drop(columns="geometry").iloc[0].to_dict(), "crs": g.crs,
                     "shoreline_km": own.to_crs(g.crs).length.sum() / 1000,
                     "check_km": own[own.quality == "check"].to_crs(g.crs).length.sum() / 1000,
                     "line_ll": own.geometry.union_all(),
                     "gap_ll": gpd.GeoSeries([gap], crs=g.crs).to_crs(4326).iloc[0],
                     "gap_km": gap.length / 1000})
    return pd.DataFrame(rows)


def scalebar(ax, km: float, x0: float, y0: float, lat: float) -> None:
    """Scale bar in degrees of longitude at latitude `lat` (axes in EPSG:4326)."""
    dx = km / (111.32 * np.cos(np.radians(lat)))
    ax.plot([x0, x0 + dx], [y0, y0], color=INK, lw=2, solid_capstyle="butt")
    ax.text(x0 + dx / 2, y0, f"{km:g} km", ha="center", va="bottom", fontsize=8, color=INK)


def overview(units: pd.DataFrame, regions: gpd.GeoDataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    regions.plot(ax=ax, color=LAND, edgecolor="white", linewidth=0.6)
    regions[regions.DEN_REG.isin(ORDER)].plot(ax=ax, color=LAND_FOCUS, edgecolor="white", linewidth=0.8)
    gpd.GeoSeries(list(units.line_ll), crs=4326).plot(ax=ax, color=LINE, linewidth=0.9)
    labels = {"Abruzzo": (13.95, 42.25), "Molise": (14.55, 41.68), "Puglia": (16.45, 40.95),
              "Basilicata": (16.05, 40.45), "Calabria": (16.35, 39.05), "Campania": (14.85, 40.85),
              "Sicilia": (14.15, 37.55), "Sardegna": (9.0, 40.05)}
    for name, (x, y) in labels.items():
        ax.text(x, y, name, ha="center", va="center", fontsize=9, color=INK, weight="bold")
    ax.set_xlim(7.9, 18.8); ax.set_ylim(35.3, 43.2); ax.set_aspect(1 / np.cos(np.radians(39.5)))
    ax.set_axis_off()
    scalebar(ax, 100, 8.3, 35.7, 36)
    ax.legend(handles=[Line2D([], [], color=LINE, lw=2, label="2026 shoreline (Sentinel-2)")],
              loc="upper right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig01_overview.pdf"); plt.close(fig)


def flowchart() -> None:
    steps = [("Sentinel-2 images, 2026", "80–950 scenes per unit\nclouds masked (Cloud Score+)"),
             ("Annual median composite", "10 m pixels; green, red, NIR\nonly near the coast"),
             ("Water index (NDWI)", "(green − NIR) / (green + NIR)"),
             ("Canny–Otsu threshold", "set from edges near the coast,\nnever below 0"),
             ("Land / sea map", "near-infrared check: bright sand\nis never sea; islands kept"),
             ("2026 shoreline", "sub-pixel contour, kept within\n1 km of the ISTAT coastline")]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 3); ax.set_ylim(0, 2); ax.set_axis_off()
    w, h = 0.84, 0.72
    pos = [(0, 1), (1, 1), (2, 1), (2, 0), (1, 0), (0, 0)]  # snake: left to right, then right to left
    for i, ((title, body), (cx, cy)) in enumerate(zip(steps, pos)):
        x, y = cx + (1 - w) / 2, cy + (1 - h) / 2
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.05",
                                    facecolor="#eef5fd" if i < 5 else "#cce3fd", edgecolor=LINE, lw=1))
        ax.text(x + w / 2, y + h * 0.72, f"{i + 1}. {title}", ha="center", va="center", fontsize=8.4,
                weight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=8, color=INK2, linespacing=1.3)
    arrows = [((0.92, 1.5), (1.08, 1.5)), ((1.92, 1.5), (2.08, 1.5)), ((2.5, 1.14), (2.5, 0.86)),
              ((2.08, 0.5), (1.92, 0.5)), ((1.08, 0.5), (0.92, 0.5))]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "fig02_method.pdf"); plt.close(fig)


def bars(summary: pd.DataFrame) -> None:
    s = summary.set_index("region").loc[ORDER[::-1]]
    y = np.arange(len(s))
    # coverage
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.barh(y, s.coverage_pct, color=LINE, height=0.6)
    for yi, v in zip(y, s.coverage_pct):
        ax.text(v - 1, yi, f"{v:.1f} %", ha="right", va="center", color="white", fontsize=8, weight="bold")
    ax.set_yticks(y, s.index); ax.set_xlim(0, 100); ax.set_xlabel("ISTAT coastline with a 2026 shoreline within 250 m (%)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig03_coverage.pdf"); plt.close(fig)
    # lengths
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    h = 0.36
    ax.barh(y + h / 2 + 0.01, s.istat_coast_km, height=h, color="#9c9c9c", label="ISTAT coastline")
    ax.barh(y - h / 2 - 0.01, s.shoreline_km, height=h, color=LINE, label="2026 shoreline mapped")
    for yi, a, b in zip(y, s.istat_coast_km, s.shoreline_km):
        ax.text(a + 15, yi + h / 2, f"{a:,.0f}", va="center", fontsize=7.5, color=INK2)
        ax.text(b + 15, yi - h / 2, f"{b:,.0f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, s.index); ax.set_xlabel("Length (km)")
    ax.set_xlim(0, s.shoreline_km.max() * 1.12)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig04_lengths.pdf"); plt.close(fig)


LABEL_SHIFT = {"Agrigento": (-0.25, 0.12), "Caltanissetta": (0.3, -0.2), "Gallura Nord-Est Sardegna": (-0.12, -0.08),
               "Sulcis Iglesiente": (0.2, 0.08), "Vibo Valentia": (0.15, 0.0), "Reggio Calabria": (0.2, 0.0)}
LABEL_NAME = {"Gallura Nord-Est Sardegna": "Gallura NE Sardegna"}


def region_maps(units: pd.DataFrame, regions: gpd.GeoDataFrame, provinces: gpd.GeoDataFrame) -> None:
    for i, region in enumerate(ORDER, start=1):
        part = units[units.region == region]
        lines = gpd.GeoSeries(list(part.line_ll), crs=4326)
        gaps = gpd.GeoSeries([g for g in part.gap_ll if not g.is_empty], crs=4326)
        focus = regions[regions.DEN_REG == region]
        x0, y0, x1, y1 = gpd.GeoSeries([g for g in list(part.line_ll) + list(part.gap_ll) if not g.is_empty],
                                       crs=4326).total_bounds  # frame on the coast, not the whole region
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cos = np.cos(np.radians(cy))
        side = max((x1 - x0) * cos, y1 - y0) * 1.12 + 0.12  # square view, in degrees of latitude
        x0, x1, y0, y1 = cx - side / 2 / cos, cx + side / 2 / cos, cy - side / 2, cy + side / 2
        mx = my = 0.0
        fig, ax = plt.subplots(figsize=(7.2, 7.2))
        regions.plot(ax=ax, color=LAND, edgecolor="white", linewidth=0.6)
        focus.plot(ax=ax, color=LAND_FOCUS, edgecolor="white", linewidth=0.6)
        if len(gaps):
            gaps.plot(ax=ax, color=GAP, linewidth=3.2)
        lines.plot(ax=ax, color=LINE, linewidth=1.4)
        provs = provinces[provinces.COD_REG.astype(int) == int(focus.COD_REG.iloc[0])]
        provs = provs[provs.DEN_UTS.isin(set(part.province))]
        view = box(x0 - mx, y0 - my, x1 + mx, y1 + my)
        for _, p in provs.iterrows():
            inside = p.geometry.intersection(view.buffer(-0.03))
            if inside.is_empty or inside.area < 0.002:
                continue
            pt = inside.representative_point()
            dx, dy = LABEL_SHIFT.get(p.DEN_UTS, (0, 0))
            ax.text(pt.x + dx, pt.y + dy, LABEL_NAME.get(p.DEN_UTS, p.DEN_UTS), ha="center", va="center",
                    fontsize=10, color=INK2)
        ax.set_xlim(x0 - mx, x1 + mx); ax.set_ylim(y0 - my, y1 + my)
        ax.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)))
        ax.set_axis_off()
        span = (x1 - x0) * 111.32 * np.cos(np.radians((y0 + y1) / 2))
        km = 10 if span < 120 else 25 if span < 250 else 50
        scalebar(ax, km, x0 + (x1 - x0) * 0.04, y0 + (y1 - y0) * 0.04, (y0 + y1) / 2)
        handles = [Line2D([], [], color=LINE, lw=2, label="2026 shoreline (this work)"),
                   Line2D([], [], color=GAP, lw=3, label="ISTAT coast without a 2026 line"),
                   matplotlib.patches.Patch(color=LAND_FOCUS, label=region)]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
                  fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / f"fig_region_{i:02d}_{region.lower()}.pdf"); plt.close(fig)


CLOSEUPS = [("s26_catanzaro_lamezia_terme", 38.915, 16.215, 1.5, "(a) Wide beach: Lamezia Terme (Calabria)"),
            ("s26_bari", 40.996, 17.218, 1.5, "(b) Rocky coast: Polignano a Mare (Puglia)"),
            ("s26_cagliari", 39.205, 9.170, 2.6, "(c) Beach by salt pans: Poetto (Sardegna)"),
            ("s26_foggia", 41.915, 15.305, 2.0, "(d) River mouth: Fortore (Puglia)"),
            ("s26_napoli", 40.835, 14.262, 2.6, "(e) Port: Napoli (Campania)"),
            ("s26_trapani", 37.890, 12.462, 2.6, "(f) Limitation, salt pans: Trapani (Sicilia)")]


def closeups() -> None:
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=3, foreground="black")]
    final = gpd.read_file(ROOT / "results" / "shorelines_2026_southern_italy.gpkg")
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 10.6))
    for ax, (stem, lat, lon, half_km, title) in zip(axes.ravel(), CLOSEUPS):
        half = half_km * 1000
        comp = ROOT / "data" / "processed" / "composites_sentinel2" / f"{stem}_sentinel2_2026.tif"
        with rasterio.open(comp) as src:
            x, y = Transformer.from_crs(4326, src.crs, always_xy=True).transform(lon, lat)
            win = from_bounds(x - half, y - half, x + half, y + half, src.transform)
            names = list(src.descriptions)
            rgb = np.stack([src.read(names.index(b) + 1, window=win, boundless=True, fill_value=-32768)
                            for b in ("nir", "red", "green")], -1).astype(float)
            crs = src.crs
        bad = rgb[..., 0] < -1000
        rgb = np.clip(rgb / 3200, 0, 1) ** 0.8
        rgb[bad] = 1
        ext = (x - half, x + half, y - half, y + half)
        ax.imshow(rgb, extent=ext)
        ref = gpd.read_file(ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg",
                            layer="reference_coastline").to_crs(crs)
        line = final[final.unit == stem].to_crs(crs)
        ref.plot(ax=ax, color="white", linewidth=1.0, linestyle=(0, (3, 2)))
        for quality, colour in (("ok", "#ffd400"), ("check", "#ff4fd8")):
            if (line.quality == quality).any():
                line[line.quality == quality].plot(ax=ax, color=colour, linewidth=1.3)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.set_title(title, fontsize=8.5, loc="left")
        bar = 500 if half_km < 1.8 else 1000 if half_km < 3 else 2000
        bx, by = ext[1] - 2 * half * 0.06 - bar, ext[2] + 2 * half * 0.06
        ax.plot([bx, bx + bar], [by, by], color="white", lw=2.5, path_effects=halo)
        ax.text(bx + bar / 2, by + 2 * half * 0.025, f"{bar / 1000:g} km", color="white", ha="center",
                fontsize=8, path_effects=halo)
    handles = [Line2D([], [], color="#ffd400", lw=2, label="2026 shoreline (this work)"),
               Line2D([], [], color="#ff4fd8", lw=2, label="marked \"check\""),
               Line2D([], [], color="#666666", lw=1.2, linestyle=(0, (3, 2)), label="ISTAT coastline (reference)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "fig05_closeups.png", dpi=220); plt.close(fig)


LABELS = {"s26_catanzaro": "Catanzaro (Ionian coast)", "s26_catanzaro_lamezia_terme": "Catanzaro (Tyrrhenian, Lamezia)",
          "s26_cosenza": "Cosenza (Tyrrhenian coast)", "s26_cosenza_corigliano_rossano": "Cosenza (Ionian, Corigliano-Rossano)",
          "s26_foggia": "Foggia (mainland)", "s26_foggia_isole_tremiti": "Tremiti: San Domino, San Nicola, Capraia",
          "s26_foggia_isole_tremiti_2": "Tremiti: Pianosa", "s26_messina": "Messina (mainland)",
          "s26_messina_lipari": "Aeolian: Lipari, Vulcano, Salina, Panarea, Stromboli",
          "s26_messina_lipari_2": "Aeolian: Filicudi", "s26_messina_lipari_3": "Aeolian: Alicudi",
          "s26_agrigento": "Agrigento (mainland)", "s26_agrigento_lampedusa_e_linosa": "Pelagie: Lampedusa",
          "s26_agrigento_lampedusa_e_linosa_2": "Pelagie: Linosa", "s26_agrigento_lampedusa_e_linosa_3": "Pelagie: Lampione",
          "s26_palermo": "Palermo (mainland)", "s26_palermo_ustica": "Ustica", "s26_trapani": "Trapani (mainland)",
          "s26_trapani_favignana": "Egadi Islands", "s26_trapani_pantelleria": "Pantelleria",
          "s26_matera": "Matera (Ionian coast)", "s26_potenza": "Potenza (Maratea, Tyrrhenian)",
          "s26_campobasso": "Campobasso", "s26_gallura_nord_est_sardegna": "Gallura Nord-Est Sardegna"}


def span(a: float, b: float, fmt: str = "{:.0f}") -> str:
    return fmt.format(a) if fmt.format(a) == fmt.format(b) else f"{fmt.format(a)}--{fmt.format(b)}"


def tables(units: pd.DataFrame, summary: pd.DataFrame) -> None:
    def esc(s: str) -> str:
        return str(s).replace("_", r"\_").replace("&", r"\&")

    lines = []
    for r in ORDER:
        s = summary[summary.region == r].iloc[0]
        lines.append(f"{r} & {int(s.units)} & {s.istat_coast_km:,.0f} & {s.shoreline_km:,.0f} & "
                     f"{s.coverage_pct:.1f} & {span(s.scenes_min, s.scenes_max)} & "
                     f"{span(s.uncert_m_min, s.uncert_m_max)} \\\\")
    tot = summary.sum(numeric_only=True)
    cov = (summary.coverage_pct * summary.istat_coast_km).sum() / summary.istat_coast_km.sum()
    lines.append(r"\midrule")
    lines.append(f"\\textbf{{Total}} & {int(tot.units)} & \\textbf{{{tot.istat_coast_km:,.0f}}} & "
                 f"\\textbf{{{tot.shoreline_km:,.0f}}} & \\textbf{{{cov:.1f}}} & "
                 f"{int(units.scenes.min())}--{int(units.scenes.max())} & "
                 f"{units.uncert_m.min():.0f}--{units.uncert_m.max():.0f} \\\\")
    (TAB / "regions.tex").write_text("\n".join(lines).replace(",", "\\,"), encoding="utf-8")

    rows = []
    for r in ORDER:
        part = units[units.region == r].sort_values("unit")
        for _, u in part.iterrows():
            label = LABELS.get(u["unit"], u["province"])
            rows.append(f"{r} & {esc(label)} & {u.scenes} & {int(u.images_to[8:])} & {u.threshold:+.3f} & "
                        f"{esc(u.tide_station)} & {u.uncert_m:.0f} & {u.istat_coast_km:.1f} & "
                        f"{u.shoreline_km:.1f} & {u.coverage_pct:.1f} \\\\")
    (TAB / "units.tex").write_text("\n".join(rows), encoding="utf-8")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    regions = gpd.read_file(ISTAT / "Reg01012026_g" / "Reg01012026_g_WGS84.shp").to_crs(4326)
    provinces = gpd.read_file(ISTAT / "ProvCM01012026_g" / "ProvCM01012026_g_WGS84.shp").to_crs(4326)
    units = load_units()
    summary = units.groupby("region").apply(lambda x: pd.Series({
        "units": len(x), "istat_coast_km": x.istat_coast_km.sum(), "shoreline_km": x.shoreline_km.sum(),
        "coverage_pct": (x.coverage_pct * x.istat_coast_km).sum() / x.istat_coast_km.sum(),
        "gap_km": x.gap_km.sum(), "scenes_min": x.scenes.min(), "scenes_max": x.scenes.max(),
        "uncert_m_min": x.uncert_m.min(), "uncert_m_max": x.uncert_m.max(),
        "images_to_min": x.images_to.min(), "images_to_max": x.images_to.max()}), include_groups=False).reset_index()
    summary.to_csv(OUT / "summary_by_region.csv", index=False)
    print(summary.round(1).to_string(index=False))
    print("total km", units.shoreline_km.sum(), "check km", units.check_km.sum(), "scenes", units.scenes.min(), units.scenes.max(),
          "coverage", (units.coverage_pct * units.istat_coast_km).sum() / units.istat_coast_km.sum())
    print(units.sort_values("gap_km", ascending=False)[["unit", "gap_km", "coverage_pct"]].head(12).round(2).to_string(index=False))
    for u in units.itertuples():
        if u.gap_km > 0.5:
            parts = gpd.GeoSeries([u.gap_ll], crs=4326).explode().reset_index(drop=True)
            km = parts.to_crs(u.crs).length / 1000
            top = km.sort_values(ascending=False).head(4)
            print(u.unit, len(km), "pieces; longest:", [(round(v, 2), round(parts[i].centroid.y, 3), round(parts[i].centroid.x, 3)) for i, v in top.items()])
    overview(units, regions)
    flowchart()
    bars(summary)
    region_maps(units, regions, provinces)
    closeups()
    tables(units, summary)
    print("figures:", sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
