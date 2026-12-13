"""Drape metrics from a settled mesh."""

from __future__ import annotations

import numpy as np

from .mesh import ClothMesh


def projected_area(x: np.ndarray, triangles: np.ndarray, pixel: float = 0.25e-3) -> float:
    """Area of the union of triangle shadows on the xy plane (the Cusick shadow), by rasterising.

    Overlapping folds count once, as in the real shadow. Error is about one pixel along the
    outline (~0.25 mm by default).
    """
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
    return float(img.sum()) * pixel * pixel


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
