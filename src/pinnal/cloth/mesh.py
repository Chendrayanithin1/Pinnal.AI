"""Regular particle grid for a knitted sheet.

Conventions (used everywhere in Pinnal):
- x axis = course direction, y axis = wale direction, z = up.
- Grid node (i, j) sits at x = i*h, y = j*h (shifted so the grid centre is `center`).
- "Wale bending" means curvature along y (fold lines parallel to x), matching how
  textile tests name a specimen by its long axis.

Topology:
- structural springs: grid edges along x (course) and y (wale)
- shear springs: both diagonals of every cell
- skip-one bending springs: (i, i+2) along x and y
- triangles: two per cell; the diagonal alternates with (i + j) parity so there's no
  global directional bias
- hinges: every interior edge shared by two triangles, for dihedral bending

The grid can be masked to a disc (Cusick specimen). Only complete cells are kept, so
the boundary is a staircase; vertex areas and spring "tributary widths" are computed
from the cells that actually exist, so the continuum mapping stays consistent at the
boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

COURSE, WALE, DIAGONAL = 0, 1, 2


@dataclass
class ClothMesh:
    h: float  # grid spacing (m)
    positions: np.ndarray  # (n, 3) rest positions
    grid_ij: np.ndarray  # (n, 2) integer grid coordinates
    triangles: np.ndarray  # (t, 3), counter-clockwise seen from +z
    vertex_area: np.ndarray  # (n,) lumped area (m^2)
    struct: np.ndarray  # (s, 2)
    struct_dir: np.ndarray  # (s,) COURSE or WALE
    struct_width: np.ndarray  # (s,) tributary width (m)
    shear: np.ndarray  # (d, 2) cell diagonals (legacy shear springs, no longer used by the solver)
    shear_corners: np.ndarray  # (4*cells, 3): (course-edge end, corner, wale-edge end)
    bend: np.ndarray  # (b, 2) skip-one springs (ends of a grid-line triple)
    bend_mid: np.ndarray  # (b,) middle node of the same triple (grid-line bending)
    bend_dir: np.ndarray  # (b,) direction of the curvature they resist
    bend_width: np.ndarray  # (b,) tributary width (m)
    hinges: np.ndarray  # (e, 4): edge v0->v1 (as wound in tri 1), opposite v2 (tri 1), v3 (tri 2)
    hinge_dir: np.ndarray  # (e,) COURSE, WALE or DIAGONAL curvature direction
    hinge_area: np.ndarray  # (e,) A1 + A2 of the two adjacent triangles

    @property
    def n_vertices(self) -> int:
        return len(self.positions)

    @property
    def total_area(self) -> float:
        return float(self.vertex_area.sum())

    def find_vertex(self, i: int, j: int) -> int:
        hit = np.nonzero((self.grid_ij[:, 0] == i) & (self.grid_ij[:, 1] == j))[0]
        if len(hit) == 0:
            raise KeyError((i, j))
        return int(hit[0])


def make_grid(
    n: int,
    size: float,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    disc_radius: float | None = None,
    ny: int | None = None,
) -> ClothMesh:
    """Build an n x ny node grid (ny defaults to n) with spacing h = size/(n-1), centred on
    `center`, optionally masked to a disc. Cells are always square, so a strip of width
    `size` along x and length (ny-1)*h along y is make_grid(n, size, ny=...).

    With `disc_radius`, a cell is kept only if all four corners lie inside the disc.
    """
    nx = n
    ny = n if ny is None else ny
    if nx < 3 or ny < 3:
        raise ValueError("need at least 3 nodes per side")
    h = size / (nx - 1)
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    x = center[0] - (nx - 1) * h / 2 + ii * h
    y = center[1] - (ny - 1) * h / 2 + jj * h
    inside = np.ones((nx, ny), bool)
    if disc_radius is not None:
        inside = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= disc_radius**2 * (1 + 1e-12)

    cell = inside[:-1, :-1] & inside[1:, :-1] & inside[1:, 1:] & inside[:-1, 1:]  # (nx-1, ny-1)
    used = np.zeros((nx, ny), bool)
    used[:-1, :-1] |= cell
    used[1:, :-1] |= cell
    used[1:, 1:] |= cell
    used[:-1, 1:] |= cell
    if not used.any():
        raise ValueError("mask removed every cell")

    idx = -np.ones((nx, ny), np.int64)
    idx[used] = np.arange(used.sum())
    grid_ij = np.stack([ii[used], jj[used]], axis=1)
    positions = np.stack([x[used], y[used], np.full(used.sum(), center[2])], axis=1)

    # --- triangles (alternating diagonal) ---
    ci, cj = np.nonzero(cell)
    a = idx[ci, cj]
    b = idx[ci + 1, cj]
    c = idx[ci + 1, cj + 1]
    d = idx[ci, cj + 1]
    even = (ci + cj) % 2 == 0
    tris = np.concatenate(
        [
            np.stack([a, b, c], 1)[even],
            np.stack([a, c, d], 1)[even],
            np.stack([a, b, d], 1)[~even],
            np.stack([b, c, d], 1)[~even],
        ]
    )
    tri_area = np.full(len(tris), 0.5 * h * h)
    vertex_area = np.zeros(len(positions))
    np.add.at(vertex_area, tris.ravel(), np.repeat(tri_area / 3.0, 3))

    def cell_ok(i, j):
        ok = (i >= 0) & (j >= 0) & (i < nx - 1) & (j < ny - 1)
        out = np.zeros(np.shape(i), bool)
        out[ok] = cell[i[ok], j[ok]]
        return out

    # --- structural springs ---
    # along x between (i,j)-(i+1,j): adjacent cells (i,j-1) and (i,j)
    si, sj = np.nonzero(used[:-1, :] & used[1:, :])
    nx_cells = cell_ok(si, sj - 1).astype(int) + cell_ok(si, sj).astype(int)
    keep = nx_cells > 0
    sx = np.stack([idx[si, sj], idx[si + 1, sj]], 1)[keep]
    wx = nx_cells[keep] * h / 2
    # along y between (i,j)-(i,j+1): adjacent cells (i-1,j) and (i,j)
    si, sj = np.nonzero(used[:, :-1] & used[:, 1:])
    ny_cells = cell_ok(si - 1, sj).astype(int) + cell_ok(si, sj).astype(int)
    keep = ny_cells > 0
    sy = np.stack([idx[si, sj], idx[si, sj + 1]], 1)[keep]
    wy = ny_cells[keep] * h / 2
    struct = np.concatenate([sx, sy])
    struct_dir = np.concatenate([np.full(len(sx), COURSE), np.full(len(sy), WALE)])
    struct_width = np.concatenate([wx, wy])

    # --- shear springs: both diagonals of every cell (legacy, kept for reference) ---
    shear = np.concatenate([np.stack([a, c], 1), np.stack([b, d], 1)])
    # --- shear corners: (course-edge end, corner, wale-edge end) at each corner of each cell ---
    # a=(i,j) b=(i+1,j) c=(i+1,j+1) d=(i,j+1); course edges a-b, d-c; wale edges a-d, b-c
    shear_corners = np.concatenate([
        np.stack([b, a, d], 1),
        np.stack([a, b, c], 1),
        np.stack([d, c, b], 1),
        np.stack([c, d, a], 1),
    ])

    # --- skip-one bending springs: need both underlying structural springs ---
    sx_map = {tuple(sorted(p)): w for p, w in zip(map(tuple, sx), wx)}
    sy_map = {tuple(sorted(p)): w for p, w in zip(map(tuple, sy), wy)}
    bends, bmid, bdir, bw = [], [], [], []
    for i in range(nx - 2):
        for j in range(ny):
            p0, p1, p2 = idx[i, j], idx[i + 1, j], idx[i + 2, j]
            if min(p0, p1, p2) < 0:
                continue
            w1 = sx_map.get(tuple(sorted((p0, p1))))
            w2 = sx_map.get(tuple(sorted((p1, p2))))
            if w1 is not None and w2 is not None:
                bends.append((p0, p2)); bmid.append(p1); bdir.append(COURSE); bw.append(0.5 * (w1 + w2))
    for i in range(nx):
        for j in range(ny - 2):
            p0, p1, p2 = idx[i, j], idx[i, j + 1], idx[i, j + 2]
            if min(p0, p1, p2) < 0:
                continue
            w1 = sy_map.get(tuple(sorted((p0, p1))))
            w2 = sy_map.get(tuple(sorted((p1, p2))))
            if w1 is not None and w2 is not None:
                bends.append((p0, p2)); bmid.append(p1); bdir.append(WALE); bw.append(0.5 * (w1 + w2))
    bend = np.array(bends, np.int64).reshape(-1, 2)

    # --- hinges from triangle adjacency ---
    edge_owner: dict[tuple[int, int], tuple[int, int, int]] = {}
    hinges, hdir, harea = [], [], []
    for t, (p, q, r) in enumerate(tris):
        for v0, v1, opp in ((p, q, r), (q, r, p), (r, p, q)):
            key = (min(v0, v1), max(v0, v1))
            if key in edge_owner:
                u0, u1, u_opp = edge_owner.pop(key)
                # first triangle wound u0->u1; second one winds it u1->u0 (consistent orientation)
                hinges.append((u0, u1, u_opp, opp))
                di, dj = grid_ij[u1] - grid_ij[u0]
                if dj == 0:
                    hdir.append(WALE)  # edge along x -> resists curvature along y
                elif di == 0:
                    hdir.append(COURSE)
                else:
                    hdir.append(DIAGONAL)
                harea.append(h * h)  # two triangles of h^2/2 each
            else:
                edge_owner[key] = (v0, v1, opp)

    return ClothMesh(
        h=h,
        positions=positions,
        grid_ij=grid_ij,
        triangles=tris.astype(np.int64),
        vertex_area=vertex_area,
        struct=struct.astype(np.int64),
        struct_dir=struct_dir,
        struct_width=struct_width,
        shear=shear.astype(np.int64),
        shear_corners=shear_corners.astype(np.int64),
        bend=bend,
        bend_mid=np.array(bmid, np.int64),
        bend_dir=np.array(bdir, np.int64),
        bend_width=np.array(bw, float),
        hinges=np.array(hinges, np.int64).reshape(-1, 4),
        hinge_dir=np.array(hdir, np.int64),
        hinge_area=np.array(harea, float),
    )
