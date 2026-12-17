import { useMemo } from "react";
import { fieldColor } from "../field.js";

export const NARROW_MAX = 0.4; // colour scale for local narrowing across the pull (40%), shared by every fabric

// The simulated EN 14704-1 strip at one extension step, drawn flat (the test is planar:
// gravity off, so the solver keeps z = 0). Each triangle is coloured by how much it has
// narrowed across the pull, 1 - |F e_x|, from its deformation gradient F = d D^-1 against
// its rest shape: zero at the grips (held at full width), largest at mid-gauge. The strain
// along the pull is nearly uniform, so it would show almost nothing. Pull is always drawn vertically; for a course pull the frame is rotated.
export default function StripViewer({ frames, step, direction, width0 }) {
  const view = useMemo(() => {
    if (!frames) return null;
    const rot = direction === "course"; // course strip lies along x: swap to draw it vertically
    const P = frames.frames.map((f) => f.map(([x, y]) => (rot ? [y, x] : [x, y])));
    const rest = P[0];
    const last = P[P.length - 1];
    const xs = rest.map((p) => p[0]);
    const ysAll = [...rest, ...last].map((p) => p[1]);
    const box = { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ysAll), y1: Math.max(...ysAll) };
    // rest-shape inverse per triangle, once
    const inv = frames.triangles.map(([a, b, c]) => {
      const d11 = rest[b][0] - rest[a][0], d21 = rest[b][1] - rest[a][1];
      const d12 = rest[c][0] - rest[a][0], d22 = rest[c][1] - rest[a][1];
      const det = d11 * d22 - d12 * d21;
      return [d22 / det, -d12 / det, -d21 / det, d11 / det];
    });
    // nodes on the mid-gauge row (where EN 14704-1 width is read), and the rest outline
    const ry0 = Math.min(...rest.map((p) => p[1])), ry1 = Math.max(...rest.map((p) => p[1]));
    const tol = (frames.rest_h_mm ?? 2.5) * 0.51;
    const midIdx = rest.map((p, i) => (Math.abs(p[1] - (ry0 + ry1) / 2) < tol ? i : -1)).filter((i) => i >= 0);
    const outline = { x0: Math.min(...xs), x1: Math.max(...xs), y0: ry0, y1: ry1 };
    return { P, box, inv, midIdx, outline };
  }, [frames, direction]);

  if (!view) return null;
  const { P, box, inv, midIdx, outline } = view;
  const x = P[Math.min(step, P.length - 1)];
  const pad = 14, grip = 12;
  const W = box.x1 - box.x0 + 2 * pad + 40, H = box.y1 - box.y0 + 2 * (pad + grip);
  // SVG y grows downward; draw the moving (top) grip at the top
  const X = (p) => p[0] - box.x0 + pad + 20;
  const Y = (p) => box.y1 - p[1] + pad + grip;

  const tris = frames.triangles.map(([a, b, c], t) => {
    const [i11, i12, i21, i22] = inv[t];
    const d11 = x[b][0] - x[a][0], d21 = x[b][1] - x[a][1];
    const d12 = x[c][0] - x[a][0], d22 = x[c][1] - x[a][1];
    // F = d * Dinv; narrowing across the pull = 1 - |F e_x|
    const f11 = d11 * i11 + d12 * i21, f21 = d21 * i11 + d22 * i21;
    const narrowing = 1 - Math.hypot(f11, f21);
    const [r, g, bl] = fieldColor(narrowing / NARROW_MAX).map((v) => Math.round(v * 255));
    const pts = [a, b, c].map((n) => `${X(x[n]).toFixed(2)},${Y(x[n]).toFixed(2)}`).join(" ");
    return <polygon key={t} points={pts} fill={`rgb(${r},${g},${bl})`} stroke={`rgb(${r},${g},${bl})`} strokeWidth="0.3" />;
  });

  // current grip positions and mid-gauge width
  const ys = x.map((p) => p[1]);
  const top = Math.max(...ys), bot = Math.min(...ys);
  const row = midIdx.map((i) => x[i]);
  const wl = Math.min(...row.map((p) => p[0])), wr = Math.max(...row.map((p) => p[0]));
  const midY = row.reduce((acc, p) => acc + p[1], 0) / row.length;
  const { x0: rx0, x1: rx1, y0: ry0, y1: ry1 } = outline;

  return (
    <svg className="strip-svg" viewBox={`0 0 ${W} ${H}`} role="img"
         aria-label={`${direction} strip at ${frames.extension_pct[step]}% extension, ${(wr - wl).toFixed(1)} mm wide at mid-gauge (from ${width0} mm)`}>
      <rect className="rest-outline" x={X([rx0, 0])} y={Y([0, ry1])} width={rx1 - rx0} height={ry1 - ry0} />
      <g>{tris}</g>
      {/* grips: fixed at the bottom, moving at the top */}
      <rect className="grip" x={X([rx0, 0]) - 6} y={Y([0, top]) - grip} width={rx1 - rx0 + 12} height={grip} rx="1.5" />
      <rect className="grip" x={X([rx0, 0]) - 6} y={Y([0, bot])} width={rx1 - rx0 + 12} height={grip} rx="1.5" />
      {/* mid-gauge width dimension */}
      <line className="dim" x1={X([wl, 0])} x2={X([wr, 0])} y1={Y([0, midY])} y2={Y([0, midY])} />
      <line className="dim" x1={X([wl, 0])} x2={X([wl, 0])} y1={Y([0, midY]) - 4} y2={Y([0, midY]) + 4} />
      <line className="dim" x1={X([wr, 0])} x2={X([wr, 0])} y1={Y([0, midY]) - 4} y2={Y([0, midY]) + 4} />
    </svg>
  );
}
