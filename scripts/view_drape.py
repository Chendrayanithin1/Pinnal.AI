"""Live 3D view of the cloth solver (matplotlib; drag to rotate, close the window to stop).

Examples (from the repo root):
    .venv\\Scripts\\python.exe scripts\\view_drape.py                       # Cusick drape, 30x30, XPBD
    .venv\\Scripts\\python.exe scripts\\view_drape.py --scene sphere --n 40
    .venv\\Scripts\\python.exe scripts\\view_drape.py --scene hang --integrator semi_implicit
    .venv\\Scripts\\python.exe scripts\\view_drape.py --bending springs     # compare bending models
    .venv\\Scripts\\python.exe scripts\\view_drape.py --save out.glb        # also write the final mesh

Uses the placeholder fabric in params/phase1_placeholder.csv (all values assumed).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from pinnal.cloth.acceptance import placeholder_material  # noqa: E402
from pinnal.cloth.material import NumericalParams  # noqa: E402
from pinnal.cloth.metrics import drape_coefficient  # noqa: E402
from pinnal.cloth.mesh import make_grid  # noqa: E402
from pinnal.cloth.scenes import CUSICK_DISC_RADIUS, cusick_preview, hanging_sheet  # noqa: E402
from pinnal.cloth.sim import Scene, Simulator, Sphere  # noqa: E402
from pinnal.export import write_glb  # noqa: E402


def build(args, num):
    if args.scene == "cusick":
        s = cusick_preview(args.n, num.thickness)
        return s.mesh, s.scene, s.x0
    if args.scene == "hang":
        s = hanging_sheet(args.n)
        return s.mesh, s.scene, s.x0
    mesh = make_grid(args.n, 0.3, center=(0, 0, 0.11))
    return mesh, Scene(sphere=Sphere((0.0, 0.0, 0.0), 0.1)), mesh.positions.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=["cusick", "sphere", "hang"], default="cusick")
    ap.add_argument("--n", type=int, default=30, help="grid nodes across the sheet")
    ap.add_argument("--integrator", choices=["xpbd", "semi_implicit"], default="xpbd")
    ap.add_argument("--bending", choices=["lines", "dihedral", "springs"], default="lines")
    ap.add_argument("--seconds", type=float, default=4.0, help="simulated time")
    ap.add_argument("--self-collision", action="store_true")
    ap.add_argument("--save", help="write the final mesh as .glb")
    args = ap.parse_args()

    num = NumericalParams(self_collision=args.self_collision)
    mesh, scene, x0 = build(args, num)
    if args.integrator == "xpbd":
        dt, sub = 2e-3, 40
    else:
        probe = Simulator(mesh, placeholder_material(), num, scene, integrator="semi_implicit",
                          bending=args.bending, dt=1.0, substeps=1)
        dt, sub = 2e-3, int(np.ceil(2e-3 / (0.5 * probe.stable_dt_estimate())))
    sim = Simulator(mesh, placeholder_material(), num, scene, integrator=args.integrator,
                    bending=args.bending, dt=dt, substeps=sub, x0=x0)

    plt.ion()
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    tri = mesh.triangles
    coll = Poly3DCollection(sim.positions()[tri] * 1e3, facecolor="#c98b5a", edgecolor="#7a4e2d", linewidths=0.2)
    ax.add_collection3d(coll)
    if scene.disc is not None:
        t = np.linspace(0, 2 * np.pi, 100)
        r = scene.disc.radius * 1e3
        ax.plot(r * np.cos(t), r * np.sin(t), 0 * t, color="k")
    if scene.sphere is not None:
        u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
        R = scene.sphere.radius * 1e3
        ax.plot_wireframe(R * np.cos(u) * np.sin(v), R * np.sin(u) * np.sin(v), R * np.cos(v), color="0.6", lw=0.4)
    lim = 170
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-2 * lim + 40, 40),
           xlabel="x course (mm)", ylabel="y wale (mm)", zlabel="z (mm)")
    ax.set_box_aspect((1, 1, 1))

    frames_per_draw = 10
    while sim.time < args.seconds and plt.fignum_exists(fig.number):
        sim.run(frames_per_draw)
        x = sim.positions()
        coll.set_verts(x[tri] * 1e3)
        title = f"{args.scene} n={args.n} {args.integrator}/{args.bending}  t={sim.time:.2f}s"
        if args.scene == "cusick":
            title += f"  DC={drape_coefficient(x, mesh, CUSICK_DISC_RADIUS):.3f}"
        ax.set_title(title)
        plt.pause(0.001)

    if args.save:
        print("wrote", write_glb(args.save, sim.positions(), tri))
    plt.ioff()
    if plt.fignum_exists(fig.number):
        plt.show()


if __name__ == "__main__":
    main()
