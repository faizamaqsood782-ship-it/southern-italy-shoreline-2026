"""Functions shared by the scripts: water index, Canny-Otsu threshold, land/sea contour.

Label convention: 0 = land, 1 = water, 255 = no data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
import shapely
from scipy import ndimage
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge
from skimage.feature import canny
from skimage.filters import threshold_otsu
from skimage.measure import find_contours

NODATA = 255


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """NDWI clipped to [-1, 1]: reflectance can be slightly negative over dark water, which pushes the
    raw ratio outside that range."""
    green, nir = green.astype(np.float32), nir.astype(np.float32)
    total = green + nir
    out = np.zeros_like(total)
    np.divide(green - nir, total, out=out, where=total != 0)
    return np.clip(out, -1.0, 1.0)


def canny_otsu(index: np.ndarray, valid: np.ndarray, sigma: float = 1.0, edge_buffer_px: int = 1,
               low_quantile: float = 0.90, high_quantile: float = 0.95,
               region: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Canny edges on NDWI pick the pixels near water edges; Otsu on those pixels sets the threshold
    (Donchyts et al. 2016, the usual Earth Engine form of Canny-Otsu). Canny's hysteresis
    thresholds are gradient quantiles, so only the strongest edges are used.

    `region` limits which edges set the threshold (e.g. a strip along the coast). Without it,
    inland field edges can dominate and give thresholds inside the land range."""
    edges = canny(index, sigma=sigma, low_threshold=low_quantile, high_threshold=high_quantile,
                  use_quantiles=True, mask=valid)
    near_edge = ndimage.binary_dilation(edges, iterations=edge_buffer_px) & valid
    if region is not None:
        near_edge &= region
    if near_edge.sum() < 100:
        raise ValueError("Too few edge pixels for Canny-Otsu")
    threshold = float(threshold_otsu(index[near_edge]))
    return _classify(index, valid, threshold), threshold


def _classify(index: np.ndarray, valid: np.ndarray, threshold: float) -> np.ndarray:
    out = np.full(index.shape, NODATA, dtype=np.uint8)
    out[valid] = (index[valid] > threshold).astype(np.uint8)
    return out


def read_composite(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with rasterio.open(path) as src:
        names = list(src.descriptions)
        green, nir, clear = (src.read(names.index(b) + 1) for b in ("green", "nir", "clear_obs"))
        profile = src.profile
    valid = (green != -32768) & (nir != -32768)
    index = ndwi(green / 10000.0, nir / 10000.0)
    return index, valid, clear, profile


def contour_lines(land: np.ndarray, usable: np.ndarray, transform) -> list[LineString]:
    """Sub-pixel land/sea contour in map coordinates, drawn only where `usable` is True."""
    lines = []
    for contour in find_contours(land.astype(np.float32), 0.5, mask=usable):
        if len(contour) < 2:
            continue
        rows, cols = contour[:, 0], contour[:, 1]
        xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
        lines.append(LineString(np.column_stack([xs, ys])))
    return lines


def clip_lines(lines: list[LineString], zone, min_length_m: float) -> MultiLineString:
    pieces = []
    for line in lines:
        clipped = line.intersection(zone)
        for part in getattr(clipped, "geoms", [clipped]):
            if part.geom_type == "LineString" and part.length >= min_length_m:
                pieces.append(part)
    merged = linemerge(pieces) if pieces else MultiLineString()
    parts = [p for p in getattr(merged, "geoms", [merged]) if not p.is_empty]
    return MultiLineString(parts)


def drop_far_pieces(lines: MultiLineString, coast, max_offset_m: float) -> MultiLineString:
    """Drop pieces whose median distance from the reference (ISTAT) coastline exceeds max_offset_m.

    Such pieces appear where shallow water is taken for land."""
    keep = []
    for part in lines.geoms:
        pts = [part.interpolate(f, normalized=True) for f in np.linspace(0, 1, 21)]
        if np.median([p.distance(coast) for p in pts]) <= max_offset_m:
            keep.append(part)
    return MultiLineString(keep)


def points_along(geometry, step_m: float = 25.0) -> np.ndarray:
    """Points every step_m along a line geometry."""
    out = [shapely.line_interpolate_point(p, np.arange(0, p.length, step_m)) for p in shapely.get_parts(geometry) if p.length]
    return np.concatenate(out) if out else np.array([])
