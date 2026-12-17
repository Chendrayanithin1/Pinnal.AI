// Engineering line chart in SVG. Series are told apart by their name label and line style
// (solid / dashed), never by colour alone; the viewed fabric draws in the accent, others faint.

function niceMax(v) {
  const p = 10 ** Math.floor(Math.log10(v));
  return [1, 1.2, 1.6, 2, 2.5, 3, 4, 5, 6, 8, 10].map((s) => s * p).find((c) => c >= v); // divisible into 4 ticks
}

export default function LineChart({ series, xLabel, yLabel, xMax, yMax: rawYMax, width = 640, height = 330,
                                    labelRoom = 170, yMin = 0, cursorX = null }) {
  const yMax = yMin ? rawYMax : niceMax(rawYMax);
  const m = { l: 66, r: labelRoom, t: 14, b: 52 };
  const W = width - m.l - m.r, H = height - m.t - m.b;
  const sx = (x) => m.l + (x / xMax) * W, sy = (y) => m.t + H - ((y - yMin) / (yMax - yMin)) * H;
  const ticks = (max, n, min = 0) => Array.from({ length: n + 1 }, (_, i) => min + ((max - min) * i) / n);
  const fmt = (v) => (v >= 100 ? Math.round(v) : Number(v.toPrecision(2)));
  const ordered = [...series].sort((a, b) => Number(b.faint) - Number(a.faint)); // accent draws on top
  // End labels sit at each line's last point; push them apart so no two overlap (>= 17 px).
  const labelY = {};
  ordered
    .map((s) => ({ name: s.name, y: sy(Math.min(s.y[s.y.length - 1], yMax)) + 5 }))
    .sort((a, b) => a.y - b.y)
    .forEach((l, i, arr) => {
      const prev = i ? labelY[arr[i - 1].name] : -Infinity;
      labelY[l.name] = Math.max(l.y, prev + 17);
    });
  const overflow = Math.max(0, ...Object.values(labelY)) - (m.t + H + 5);
  if (overflow > 0) for (const k of Object.keys(labelY)) labelY[k] -= overflow; // keep inside the plot
  return (
    <svg className="chart" width="100%" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${yLabel} against ${xLabel}`}>
      {ticks(yMax, 4, yMin).map((t) => (
        <g key={`y${t}`}>
          <line className="grid" x1={m.l} x2={m.l + W} y1={sy(t)} y2={sy(t)} />
          <text x={m.l - 10} y={sy(t) + 5} textAnchor="end">{fmt(t)}</text>
        </g>
      ))}
      {ticks(xMax, 4).map((t) => <text key={`x${t}`} x={sx(t)} y={m.t + H + 24} textAnchor="middle">{fmt(t)}</text>)}
      <line className="axis" x1={m.l} x2={m.l + W} y1={m.t + H} y2={m.t + H} />
      <line className="axis" x1={m.l} x2={m.l} y1={m.t} y2={m.t + H} />
      <text x={m.l + W / 2} y={height - 6} textAnchor="middle">{xLabel}</text>
      <text x={16} y={m.t + H / 2} textAnchor="middle" transform={`rotate(-90 16 ${m.t + H / 2})`}>{yLabel}</text>
      {cursorX != null && (
        <line className="cursor" x1={sx(cursorX)} x2={sx(cursorX)} y1={m.t} y2={m.t + H} />
      )}
      {ordered.map((s) => {
        const pts = s.x.map((x, i) => [sx(Math.min(x, xMax)), sy(Math.min(s.y[i], yMax))]);
        const last = pts[pts.length - 1];
        return (
          <g key={s.name}>
            <polyline points={pts.map((p) => p.join(",")).join(" ")} fill="none"
                      stroke={s.faint ? "#5b636e" : "var(--accent)"} strokeWidth={s.faint ? 1.6 : 3}
                      strokeDasharray={s.dash ? "7 5" : undefined} />
            <text x={last[0] + 8} y={labelY[s.name]} className={s.faint ? "faint" : "lead"}>{s.name}</text>
          </g>
        );
      })}
    </svg>
  );
}
