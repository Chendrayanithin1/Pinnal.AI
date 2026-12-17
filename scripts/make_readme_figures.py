"""Build the README figures in docs/images/ from results already on disk (no simulation runs).

    .venv\\Scripts\\python.exe scripts\\make_readme_figures.py

- drape_3d.png        three simulated Cusick drapes (softest, middle, stiffest), from their .glb
- wicking.gif         a sweat drop spreading on cotton jersey over 60 s (the wick_*.png frames)
- stretch.png, cantilever.png, cusick_fleece.png   copied validation plots
"""

import json
import shutil
import struct
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "demo_assets"
OUT = ROOT / "docs" / "images"
DRAPES = [  # (fabric id, label): low, middle and high drape coefficient
    ("polyester_elastane_jersey_180", "Poly-elastane jersey 180 g/m²"),
    ("cotton_jersey_180", "Cotton jersey 180 g/m²"),
    ("cotton_poly_fleece_300", "Cotton-poly fleece 300 g/m²"),
]


def read_glb(path: Path):
    """Positions and triangles from a GLB written by pinnal.export.write_glb (y-up)."""
    data = path.read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + jlen])
    bin_ = data[20 + jlen + 8:]
    acc, views = gltf["accessors"], gltf["bufferViews"]

    def get(i, dtype, width):
        v = views[acc[i]["bufferView"]]
        a = np.frombuffer(bin_, dtype=dtype, count=acc[i]["count"] * width, offset=v["byteOffset"])
        return a.reshape(-1, width) if width > 1 else a

    prim = gltf["meshes"][0]["primitives"][0]
    pos = get(prim["attributes"]["POSITION"], np.float32, 3)
    tri = get(prim["indices"], np.uint32, 1).reshape(-1, 3)
    return pos, tri


def drape_figure():
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Circle

    fig = plt.figure(figsize=(12, 6.6), dpi=130)
    gs = fig.add_gridspec(2, 3, height_ratios=[0.62, 1])
    for k, (fid, label) in enumerate(DRAPES):
        summ = json.loads((ASSETS / f"demo_{fid}" / "summary.json").read_text(encoding="utf-8"))
        dc = summ["drape"]["drape_coefficient_mean"]
        pos, tri = read_glb(ASSETS / f"demo_{fid}" / "drape_median.glb")
        x, y, z = pos[:, 0] * 1000, -pos[:, 2] * 1000, pos[:, 1] * 1000  # back to z-up, mm
        x, y = x - x.mean(), y - y.mean()

        ax = fig.add_subplot(gs[0, k], projection="3d")
        ax.plot_trisurf(x, y, z, triangles=tri, color="#5b86b5", edgecolor="none", linewidth=0,
                        antialiased=False, shade=True, lightsource=LightSource(azdeg=300, altdeg=40))
        ax.view_init(elev=24, azim=-55)
        r = 120
        ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(z.max() - 2 * r * 0.55, z.max())
        ax.set_box_aspect((1, 1, 0.55))
        ax.set_axis_off()
        ax.set_title(label, fontsize=11, pad=0)

        ax2 = fig.add_subplot(gs[1, k])
        ax2.add_collection(PolyCollection(np.stack([x, y], 1)[tri], facecolor="#5b86b5", edgecolor="none"))
        ax2.add_patch(Circle((0, 0), 90, fill=False, ls="--", lw=1.2, color="#222"))
        ax2.add_patch(Circle((0, 0), 150, fill=False, lw=0.8, color="#999"))
        ax2.set_xlim(-155, 155); ax2.set_ylim(-155, 155); ax2.set_aspect("equal"); ax2.axis("off")
        ax2.set_title(f"shadow from above, drape coefficient {dc:.3f}", fontsize=10)
    fig.text(0.5, 0.015, "Top: 3D view. Bottom: the shadow, with the 180 mm support disc (dashed) and the flat "
             "300 mm specimen (grey).\nDrape coefficient = shadow area outside the disc / ring area: "
             "lower = softer, more fluid drape.", ha="center", fontsize=9.5, color="#333")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.09, wspace=0.02, hspace=0.08)
    fig.savefig(OUT / "drape_3d.png")
    plt.close(fig)


def wicking_gif():
    frames = sorted((ASSETS / "demo_cotton_jersey_180").glob("wick_*.png"))
    imgs = [Image.open(f).convert("P", palette=Image.ADAPTIVE, colors=64).resize((420, 420)) for f in frames]
    imgs[0].save(OUT / "wicking.gif", save_all=True, append_images=imgs[1:], duration=120, loop=0,
                 optimize=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    drape_figure()
    wicking_gif()
    shutil.copy(ROOT / "results/phase2/stretch_wale/stretch.png", OUT / "stretch.png")
    shutil.copy(ROOT / "results/phase2/cantilever_wale/cantilever.png", OUT / "cantilever.png")
    shutil.copy(ASSETS / "demo_cotton_poly_fleece_300/cusick.png", OUT / "cusick_fleece.png")
    for p in sorted(OUT.iterdir()):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
