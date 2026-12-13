"""Portable outputs for any frontend (web app, mobile, Streamlit).

- `write_glb`: a binary glTF 2.0 mesh (positions, normals, triangle indices), readable by
  three.js, Babylon.js, model-viewer, Blender and so on. The solver's z-up frame is
  converted to glTF's y-up frame.
- `write_metrics`: JSON with the numbers and their provenance.

Standard library and NumPy only, so there are no extra dependencies.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


def vertex_normals(x: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a, b, c = (x[triangles[:, k]] for k in range(3))
    fn = np.cross(b - a, c - a)  # area-weighted
    n = np.zeros_like(x)
    for k in range(3):
        np.add.at(n, triangles[:, k], fn)
    L = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(L > 0, L, 1)


def _z_up_to_y_up(p: np.ndarray) -> np.ndarray:
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)


def write_glb(path: str | Path, x: np.ndarray, triangles: np.ndarray, name: str = "fabric") -> Path:
    pos = _z_up_to_y_up(x).astype(np.float32)
    nrm = _z_up_to_y_up(vertex_normals(x, triangles)).astype(np.float32)
    idx = triangles.astype(np.uint32).ravel()
    blobs = [pos.tobytes(), nrm.tobytes(), idx.tobytes()]
    offsets, buf = [], b""
    for blob in blobs:
        offsets.append(len(buf))
        buf += blob + b"\x00" * ((4 - len(blob) % 4) % 4)
    gltf = {
        "asset": {"version": "2.0", "generator": "pinnal"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0], "byteLength": len(blobs[0]), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1], "byteLength": len(blobs[1]), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2], "byteLength": len(blobs[2]), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(buf)
    out = struct.pack("<4sII", b"glTF", 2, total)
    out += struct.pack("<I4s", len(js), b"JSON") + js
    out += struct.pack("<I4s", len(buf), b"BIN\x00") + buf
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return path


def write_metrics(path: str | Path, metrics: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return path
