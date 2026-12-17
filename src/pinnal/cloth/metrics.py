"""Drape metrics from a settled mesh."""

from __future__ import annotations

import numpy as np

from .mesh import ClothMesh


def projected_area(x: np.ndarray, triangles: np.ndarray, pixel: float = 0.25e-3) -> float:
    """Area of the union of triangle shadows on the xy plane (the Cusick shadow), by rasterising.

    Overlapping folds count once, as in the real shadow. Error is about one pixel along the
    outline (~0.25 mm by default).
    """
    img, _, _ = shadow_image(x, triangles, pixel)
    return float(img.sum()) * pixel * pixel


def shadow_image(x: np.ndarray, triangles: np.ndarray, pixel: float = 0.25e-3):
    """Rasterised xy shadow. Returns (boolean image indexed [ix, iy], lower-left corner, pixel)."""
    xy = x[:, :2]
    lo = xy.min(axis=0) - 2 * pixel
    hi = xy.max(axis=0) + 2 * pixel
    shape = np.ceil((hi - lo) / pixel).astype(int)
    img = np.zeros(shape, bool)
    for tri in triangles:
        p = xy[tri]
        i0, j0 = np.floor((p.min(axis=0) - lo) / pixel).astype(int)
        i1, j1 = np.ceil((p.max(axis=0) - lo) / pixel).astype(int)
        gx = lo[0] + (np.arange(i0, i1) + 0.5) * pixel
        gy = lo[1] + (np.arange(j0, j1) + 0.5) * pixel
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        (ax, ay), (bx, by), (cx, cy) = p
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-18:
            continue
        l1 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / det
        l2 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / det
        inside = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
        img[i0:i1, j0:j1] |= inside
    return img, lo, pixel


def outline_radius(x: np.ndarray, triangles: np.ndarray, bins: int = 360, center=(0.0, 0.0),
                   pixel: float = 0.25e-3) -> np.ndarray:
    """Shadow outline as r(theta): the largest radius of the shadow in each of `bins` sectors."""
    img, lo, pixel = shadow_image(x, triangles, pixel)
    ix, iy = np.nonzero(img)
    px = lo[0] + (ix + 0.5) * pixel - center[0]
    py = lo[1] + (iy + 0.5) * pixel - center[1]
    sector = ((np.arctan2(py, px) + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    r = np.zeros(bins)
    np.maximum.at(r, sector, np.hypot(px, py))
    return r


def count_peaks(r: np.ndarray, prominence_frac: float = 0.2, smooth: int = 5) -> int:
    """Number of peaks of a closed (circular) profile whose topographic prominence is at least
    `prominence_frac` of the profile's range. A peak's prominence is its height above the
    higher of the two lowest points you must pass to reach higher ground on either side."""
    n = len(r)
    if smooth > 1:
        k = np.ones(smooth) / smooth
        r = np.convolve(np.concatenate([r[-smooth:], r, r[:smooth]]), k, "same")[smooth:-smooth]
    span = r.max() - r.min()
    if span <= 0:
        return 0
    peaks = 0
    for i in range(n):
        if not (r[i] > r[i - 1] and r[i] >= r[(i + 1) % n]):
            continue
        lowest = []
        for step in (-1, 1):
            low, j = r[i], i
            for _ in range(n - 1):
                j = (j + step) % n
                if r[j] > r[i]:
                    break
                low = min(low, r[j])
            lowest.append(low)
        if r[i] - max(lowest) >= prominence_frac * span:
            peaks += 1
    return peaks


def fold_count(x: np.ndarray, mesh: ClothMesh, prominence_frac: float = 0.2) -> int:
    """Number of drape nodes (folds) seen in the shadow outline."""
    return count_peaks(outline_radius(x, mesh.triangles), prominence_frac)


def drape_coefficient(x: np.ndarray, mesh: ClothMesh, disc_radius: float) -> float:
    """DC = (A_shadow - A_disc) / (A_flat - A_disc).

    A_flat is the flat mesh's own projected area rather than the nominal pi*R^2, so the
    staircase edge of a coarse mask doesn't bias DC between resolutions.
    """
    a_disc = np.pi * disc_radius**2
    a_flat = projected_area(mesh.positions, mesh.triangles)
    return (projected_area(x, mesh.triangles) - a_disc) / (a_flat - a_disc)


def radial_profile(x: np.ndarray, mesh: ClothMesh, r_bins: np.ndarray) -> np.ndarray:
    """Mean height drop (m, positive down) vs rest radius, for comparing meshes."""
    r0 = np.hypot(mesh.positions[:, 0], mesh.positions[:, 1])
    drop = mesh.positions[:, 2] - x[:, 2]
    idx = np.digitize(r0, r_bins) - 1
    out = np.full(len(r_bins) - 1, np.nan)
    for b in range(len(r_bins) - 1):
        sel = idx == b
        if sel.any():
            out[b] = drop[sel].mean()
    return out
