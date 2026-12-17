"""Virtual uniaxial stretch test (EN 14704-1 Method A geometry: 50 mm wide strip, 100 mm
gauge length), loading curve only, 0-60% extension (owner decision 2026-12-13).

The bottom grip is fixed and the top grip moves in steps. At each step the strip is
relaxed to equilibrium (semi-implicit Euler with heavy numerical damping, i.e. dynamic
relaxation) and the grip force is read from the internal forces. Gravity is off: the
strip weighs about 9 mN, negligible against the load.

Grip modes (since 2026-12-16, with the Poisson membrane term):
- "clamped": the real test. Grip nodes are fixed, so the strip ends cannot contract while
  the middle narrows (Poisson effect): an hourglass, and a force slightly above the
  free-edge curve. This is the computed result.
- "roller": grips hold only the pull direction and let the ends slide sideways (one node
  is anchored laterally against rigid drift). The state is uniform uniaxial tension, so
  force per width must equal the input free-edge curve T(eps) and the width must be
  (1 - nu eps) w0 exactly. This is the validation case for the membrane model.
- "lock": every node's lateral coordinate is held. Force per width must equal the
  solver's internal law Psi'(eps) = T(eps) + (lam^2/K_other) eps (= T when nu = 0).

`lateral_lock=True/False` is kept as a shorthand for "lock" / "clamped".
"""

from __future__ import annotations

import numpy as np
import warp as wp

from ..cloth.material import NumericalParams, build_constants, tension_eval
from ..cloth.mesh import make_grid
from ..cloth.sim import Scene, Simulator
from ..export import write_glb
from .common import build_material, out_dir

R = wp.float64
V3 = wp.vec3d
DEFAULTS = {"direction": "wale", "width_mm": 50.0, "gauge_mm": 100.0, "h_mm": 2.5, "max_extension_pct": 60,
            "step_pct": 1, "v_tol": 1e-5, "relax_damping": 300.0, "lateral_lock": True}


@wp.kernel
def hold_axis(x: wp.array(dtype=V3), v: wp.array(dtype=V3), idx: wp.array(dtype=int), target: wp.array(dtype=R),
              axis: int):
    """Roller grip: node idx[i] keeps coordinate `axis` at target[i]; it is free otherwise."""
    i = wp.tid()
    n = idx[i]
    p = x[n]
    q = v[n]
    p[axis] = target[i]
    q[axis] = R(0.0)
    x[n] = p
    v[n] = q


@wp.kernel
def lock_axis(x: wp.array(dtype=V3), v: wp.array(dtype=V3), x0: wp.array(dtype=V3), axis: int):
    i = wp.tid()
    p = x[i]
    q = v[i]
    p[axis] = x0[i][axis]
    q[axis] = R(0.0)
    x[i] = p
    v[i] = q


def build_strip(direction: str, width: float, gauge: float, h: float):
    """Strip with its long (loading) axis along the wale (y) or course (x)."""
    n_w = int(round(width / h)) + 1
    n_g = int(round(gauge / h)) + 1
    if direction == "wale":
        mesh, axis = make_grid(n_w, width, ny=n_g), 1
    elif direction == "course":
        mesh, axis = make_grid(n_g, gauge, ny=n_w), 0
    else:
        raise ValueError(direction)
    return mesh, axis


def stretch_curve(cfg: dict, lateral_lock: bool | None = None, h_mm: float | None = None,
                  grips: str | None = None, keep_frames: bool = False) -> dict:
    cfg = {**DEFAULTS, **cfg}
    if grips is None:
        grips = "lock" if lateral_lock else "clamped"
    if grips not in ("clamped", "roller", "lock"):
        raise ValueError(grips)
    mat = build_material(cfg)
    h = (h_mm or cfg["h_mm"]) * 1e-3
    width, gauge = cfg["width_mm"] * 1e-3, cfg["gauge_mm"] * 1e-3
    mesh, axis = build_strip(cfg["direction"], width, gauge, h)
    lat = 1 - axis
    s = mesh.positions[:, axis]
    bottom = np.nonzero(np.isclose(s, s.min()))[0]
    top = np.nonzero(np.isclose(s, s.max()))[0]
    L0 = s.max() - s.min()
    w0 = mesh.positions[:, lat].max() - mesh.positions[:, lat].min()
    grip_nodes = np.concatenate([bottom, top])
    scene = Scene(pinned=np.zeros(0, np.int64) if grips == "roller" else grip_nodes)
    scene.gravity = 0.0
    num = NumericalParams(air_damping=cfg["relax_damping"])
    probe = Simulator(mesh, mat, num, scene, integrator="semi_implicit", dt=1.0)
    dt_step = 0.5 * probe.stable_dt_estimate()
    sim = Simulator(mesh, mat, num, scene, integrator="semi_implicit", dt=50 * dt_step, substeps=50)
    target_np = mesh.positions[grip_nodes, axis].copy()
    if grips == "lock":
        x_rest = wp.array(mesh.positions, dtype=V3, device=sim.device)
        sim.step_callback = lambda sm: wp.launch(lock_axis, mesh.n_vertices, [sm.x, sm.v, x_rest, lat],
                                                  device=sm.device)
    elif grips == "roller":
        # pull direction held on both grips; one bottom-grip node anchored sideways (rigid drift)
        anchor = bottom[np.argmin(np.abs(mesh.positions[bottom, lat] - mesh.positions[bottom, lat].mean()))]
        idx = wp.array(grip_nodes.astype(np.int32), dtype=int, device=sim.device)
        target = wp.array(target_np, dtype=R, device=sim.device)
        a_idx = wp.array(np.array([anchor], np.int32), dtype=int, device=sim.device)
        a_tgt = wp.array(np.array([mesh.positions[anchor, lat]]), dtype=R, device=sim.device)

        def roller(sm):
            wp.launch(hold_axis, len(grip_nodes), [sm.x, sm.v, idx, target, axis], device=sm.device)
            wp.launch(hold_axis, 1, [sm.x, sm.v, a_idx, a_tgt, lat], device=sm.device)
        sim.step_callback = roller
    mid = np.isclose(mesh.positions[:, axis], mesh.positions[:, axis].min() + 0.5 * L0, atol=0.51 * h)
    ext, force, width_now, settled = [0.0], [0.0], [w0], []
    frames = [mesh.positions.copy()] if keep_frames else None
    for pct in range(cfg["step_pct"], cfg["max_extension_pct"] + 1, cfg["step_pct"]):
        xt = sim.positions()[top]
        xt[:, axis] = mesh.positions[top, axis] + pct / 100 * L0
        if grips == "roller":
            target_np[len(bottom):] = xt[:, axis]
            target.assign(target_np)
        sim.set_positions(top, xt)
        ok = sim.run_until_settled(v_tol=cfg["v_tol"], hold_steps=20, max_time=sim.time + 1.0, check_every=5)
        settled.append(ok)
        F = -sim.internal_forces()[top, axis].sum()
        x = sim.positions()
        ext.append(pct)
        force.append(F)
        width_now.append(x[mid, lat].max() - x[mid, lat].min())
        if keep_frames:
            frames.append(x)
    is_wale = cfg["direction"] == "wale"
    knots = mat.tension_wale if is_wale else mat.tension_course
    K = mat.tensile_wale if is_wale else mat.tensile_course
    e = np.array(ext) / 100
    T_in = tension_eval(knots, e)[0] if knots is not None else K * e
    c = build_constants(mesh, mat, num)
    T_int = tension_eval(c.curves[0 if is_wale else 1], e)[0] if knots is not None and len(c.curves) == 2 else None
    nu = mat.poisson_wale if is_wale else mat.poisson_wale * mat.tensile_course / mat.tensile_wale
    out = {"direction": cfg["direction"], "grips": grips, "lateral_lock": grips == "lock", "h_mm": h * 1e3,
           "gauge_mm": L0 * 1e3, "width_mm": w0 * 1e3, "poisson_ratio": nu,
           "extension_pct": ext, "force_N": force, "force_per_width_N_per_m": list(np.array(force) / w0),
           "input_tension_N_per_m": list(T_in),
           "internal_tension_N_per_m": list(T_int) if T_int is not None else list(T_in),
           "mid_width_mm": list(np.array(width_now) * 1e3),
           "ideal_width_mm": list(w0 * 1e3 * (1 - nu * e)),
           "all_settled": all(settled), "_x": sim.positions(), "_mesh": mesh}
    if keep_frames:
        out["_frames"] = frames
    return out


def lock_error(curve: dict, max_strain_pct: float = 20.0) -> dict:
    """Relative error of locked force per width against the solver's internal law (the input
    T(eps) when nu = 0), up to and beyond 20%."""
    e = np.array(curve["extension_pct"])
    fw = np.array(curve["force_per_width_N_per_m"])
    T = np.array(curve.get("internal_tension_N_per_m", curve["input_tension_N_per_m"]))
    rel = np.where(T > 0, np.abs(fw - T) / np.where(T > 0, T, 1), 0.0)
    return {"max_rel_err_to_20pct": float(rel[(e > 0) & (e <= max_strain_pct)].max()),
            "max_rel_err_all": float(rel[e > 0].max())}


def run(cfg: dict) -> dict:
    cfg = {**DEFAULTS, **cfg}
    free = stretch_curve(cfg, lateral_lock=False)
    res = {"free": {k: v for k, v in free.items() if not k.startswith("_")}}
    if cfg["lateral_lock"]:
        locked = stretch_curve(cfg, lateral_lock=True)
        res["lateral_lock"] = {k: v for k, v in locked.items() if not k.startswith("_")}
        res["lateral_lock_check"] = lock_error(locked)
    d = out_dir(cfg)
    write_glb(d / f"strip_{cfg['max_extension_pct']}pct.glb", free["_x"], free["_mesh"].triangles, name=cfg["name"])
    _write_csv(res, d)
    _plot(cfg, res, d)
    return res


def _write_csv(res, d):
    f = res["free"]
    cols = {"extension_pct": f["extension_pct"], "force_N": f["force_N"],
            "force_per_width_N_per_m": f["force_per_width_N_per_m"], "mid_width_mm": f["mid_width_mm"],
            "input_tension_N_per_m": f["input_tension_N_per_m"]}
    if "lateral_lock" in res:
        cols["locked_force_per_width_N_per_m"] = res["lateral_lock"]["force_per_width_N_per_m"]
    with open(d / "curve.csv", "w", encoding="utf-8") as fh:
        fh.write(",".join(cols) + "\n")
        for row in zip(*cols.values()):
            fh.write(",".join(f"{v:.6g}" for v in row) + "\n")


def _plot(cfg, res, d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    f = res["free"]
    ax[0].plot(f["extension_pct"], f["input_tension_N_per_m"], "k--", lw=1, label="input T(ε)")
    if "lateral_lock" in res:
        lk = res["lateral_lock"]
        ax[0].plot(lk["extension_pct"], lk["force_per_width_N_per_m"], "o", ms=3, label="lateral lock (validation)")
    ax[0].plot(f["extension_pct"], f["force_per_width_N_per_m"], "-", lw=2, label="free edges (test result)")
    ax[0].set(xlabel="extension (%)", ylabel="force per width (N/m)",
              title=f"{cfg['direction']} strip, {f['width_mm']:.0f} × {f['gauge_mm']:.0f} mm")
    ax[0].legend(fontsize=8)
    ax[1].plot(f["extension_pct"], f["mid_width_mm"], "-", lw=2)
    ax[1].set(xlabel="extension (%)", ylabel="width at mid-gauge (mm)", title="Lateral contraction (free edges)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(d / "stretch.png", dpi=130)
    plt.close(fig)
