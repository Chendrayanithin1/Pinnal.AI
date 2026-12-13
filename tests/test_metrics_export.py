import json
import struct

import numpy as np
import pytest

from pinnal.cloth.metrics import drape_coefficient, projected_area, radial_profile
from pinnal.cloth.mesh import make_grid
from pinnal.export import write_glb, write_metrics


def test_projected_area_of_flat_square_and_fold():
    m = make_grid(11, 0.2)
    assert projected_area(m.positions, m.triangles) == pytest.approx(0.04, rel=1e-2)
    x = m.positions.copy()
    top = x[:, 1] > 0
    x[top, 1] = -x[top, 1]  # fold the top half flat onto the bottom half
    x[top, 2] = 1e-3
    assert projected_area(x, m.triangles) == pytest.approx(0.02, rel=3e-2)


def test_drape_coefficient_flat_is_one_and_hanging_is_zero():
    R, Rd = 0.15, 0.09
    m = make_grid(41, 0.3, disc_radius=R)
    assert drape_coefficient(m.positions, m, Rd) == pytest.approx(1.0, abs=1e-9)
    x = m.positions.copy()
    r = np.hypot(x[:, 0], x[:, 1])
    out = r > Rd
    # hang the overhang straight down off the disc edge
    x[out, 0] *= Rd / r[out]
    x[out, 1] *= Rd / r[out]
    x[out, 2] = -(r[out] - Rd)
    assert drape_coefficient(x, m, Rd) == pytest.approx(0.0, abs=0.02)


def test_radial_profile():
    m = make_grid(21, 0.3, disc_radius=0.15)
    x = m.positions.copy()
    x[:, 2] -= 0.01
    prof = radial_profile(x, m, np.linspace(0, 0.15, 6))
    assert np.allclose(prof, 0.01)


def test_glb_is_valid(tmp_path):
    m = make_grid(5, 0.1)
    p = write_glb(tmp_path / "a.glb", m.positions, m.triangles)
    data = p.read_bytes()
    magic, version, total = struct.unpack("<4sII", data[:12])
    assert magic == b"glTF" and version == 2 and total == len(data)
    jlen, jtype = struct.unpack("<I4s", data[12:20])
    assert jtype == b"JSON"
    gltf = json.loads(data[20:20 + jlen])
    assert gltf["accessors"][0]["count"] == m.n_vertices
    assert gltf["accessors"][2]["count"] == 3 * len(m.triangles)
    write_metrics(tmp_path / "m.json", {"drape_coefficient": 0.5})
    assert json.loads((tmp_path / "m.json").read_text())["drape_coefficient"] == 0.5
