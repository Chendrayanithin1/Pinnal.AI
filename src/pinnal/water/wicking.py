"""Horizontal wicking (AATCC 198-style drop spread) on a flat swatch. Capstone V0 slice of
Phase 2b.

Model: water saturation S(x, y, t) in [0, 1] (water mass per area = S * capacity) obeys
nonlinear anisotropic diffusion,
    dS/dt = d/dx( Dc S^m dS/dx ) + d/dy( Dw S^m dS/dy )
with x = course and y = wale (the cloth grid convention). This is the porous-medium
equation, a standard reduced model of capillary spreading in an unsaturated porous sheet:
the diffusivity collapses as the sheet dries, which gives the sharp wet front seen in
drop tests. Exact checks (tests/test_wicking.py):
- Mass is conserved (flux form, no-flux edges).
- A finite drop tends to the self-similar (Barenblatt) state: radius ~ t^(1/(2m+2)), and
  an ellipse of axis ratio sqrt(Dw/Dc). Starting from a round drop, the approach is
  slow for m = 3, so within a 60 s test the ratio is still rising (about 1.6 for a
  4:1 diffusivity ratio). For m = 0 (linear diffusion), variances grow exactly as 2 D t.
- From a reservoir edge, the front advances as sqrt(t) (Boltzmann similarity, the
  Washburn regime).
Out of scope for V0: evaporation and drying, gravity, through-thickness transport, and
the coupling of wetness to drape (wet fabric is heavier and softer).

Numerics: explicit finite volumes on a uniform node grid. Face diffusivity uses the mean
S. The step is dt = cfl * h^2 / (2 (Dc + Dw)), stable since S <= 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WickParams:
    D_wale: float  # m^2/s at S = 1
    D_course: float  # m^2/s at S = 1
    capacity: float  # kg/m^2 of water at S = 1
    m: float = 3.0  # nonlinearity exponent (assumed)


@dataclass
class WickResult:
    times: np.ndarray  # s
    frames: np.ndarray  # (n_frames, nx, ny) saturation
    area_mm2: np.ndarray  # wetted area (S > threshold) per frame
    axis_wale_mm: np.ndarray  # wetted extent along y (wale) per frame
    axis_course_mm: np.ndarray  # wetted extent along x (course) per frame
    mass_kg: np.ndarray  # total water per frame (should be constant)
    h: float
    size: float


def _step(S, Dc, Dw, m, dt, h):
    """One explicit flux-form step with no-flux boundaries. S is indexed [ix, iy]."""
    Sx = 0.5 * (S[1:, :] + S[:-1, :])
    Sy = 0.5 * (S[:, 1:] + S[:, :-1])
    fx = Dc * Sx**m * (S[1:, :] - S[:-1, :]) / h  # flux into the + side is -fx
    fy = Dw * Sy**m * (S[:, 1:] - S[:, :-1]) / h
    dS = np.zeros_like(S)
    dS[:-1, :] += fx
    dS[1:, :] -= fx
    dS[:, :-1] += fy
    dS[:, 1:] -= fy
    return S + dt / h * dS


def simulate_drop(p: WickParams, drop_mass_kg: float = 1e-4, size: float = 0.15, n: int = 101,
                  t_end: float = 60.0, frame_dt: float = 2.0, threshold: float = 0.05,
                  cfl: float = 0.45) -> WickResult:
    """A drop (default 0.1 g, 0.1 mL) placed at the centre of a size x size swatch."""
    h = size / (n - 1)
    x = (np.arange(n) - (n - 1) / 2) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    # initial wet disc at full saturation holding the drop's mass (one cell minimum)
    r0 = max(np.sqrt(drop_mass_kg / (p.capacity * np.pi)), 1.5 * h)
    S = (X**2 + Y**2 <= r0**2).astype(float)
    S *= drop_mass_kg / (S.sum() * h * h * p.capacity)  # exact mass, S <= 1 by construction
    S = np.minimum(S, 1.0)
    dt = cfl * h * h / (2 * (p.D_course + p.D_wale))
    frames, times = [S.copy()], [0.0]
    t, next_frame = 0.0, frame_dt
    while t < t_end - 1e-12:
        step = min(dt, next_frame - t)
        S = _step(S, p.D_course, p.D_wale, p.m, step, h)
        t += step
        if t >= next_frame - 1e-12:
            frames.append(S.copy())
            times.append(t)
            next_frame += frame_dt
    frames = np.array(frames)
    wet = frames > threshold
    area = wet.sum(axis=(1, 2)) * h * h * 1e6
    ax_c = np.array([(np.ptp(X[w]) + h) * 1e3 if w.any() else 0.0 for w in wet])
    ax_w = np.array([(np.ptp(Y[w]) + h) * 1e3 if w.any() else 0.0 for w in wet])
    mass = frames.sum(axis=(1, 2)) * h * h * p.capacity
    return WickResult(np.array(times), frames, area, ax_w, ax_c, mass, h, size)


def simulate_reservoir_edge(p: WickParams, length: float = 0.1, n: int = 201, t_end: float = 20.0,
                            threshold: float = 0.05, cfl: float = 0.45, axis: str = "wale"):
    """1D strip wicking from a reservoir held at S = 1 at one end (the Washburn regime).
    Returns (times, front positions in m)."""
    D = p.D_wale if axis == "wale" else p.D_course
    h = length / (n - 1)
    S = np.zeros(n)
    S[0] = 1.0
    dt = cfl * h * h / (2 * D)
    times, fronts = [], []
    t, checkpoints = 0.0, list(np.linspace(t_end / 10, t_end, 10))
    while checkpoints:
        step = min(dt, checkpoints[0] - t)
        Sf = 0.5 * (S[1:] + S[:-1])
        flux = D * Sf**p.m * (S[1:] - S[:-1]) / h
        dS = np.zeros_like(S)
        dS[:-1] += flux
        dS[1:] -= flux
        S = S + step / h * dS
        S[0] = 1.0  # reservoir
        t += step
        if t >= checkpoints[0] - 1e-12:
            wet = np.nonzero(S > threshold)[0]
            times.append(t)
            fronts.append(wet.max() * h if len(wet) else 0.0)
            checkpoints.pop(0)
    return np.array(times), np.array(fronts)
