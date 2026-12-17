import { useEffect, useMemo, useState } from "react";
import DrapeViewer from "./DrapeViewer.jsx";
import LineChart from "./Chart.jsx";
import StripViewer, { NARROW_MAX } from "./StripViewer.jsx";
import { TESTS, testReady } from "./Explorer.jsx";
import { TEST_ICON } from "./Icons.jsx";
import { DROP_MAX_MM, FIELD_GRADIENT } from "../field.js";
import { look } from "../lib.js";

function ColorBar({ max, unit, label }) {
  return (
    <div className="colorbar" aria-label={`${label}: colour scale 0 to ${max} ${unit}`}>
      <span className="cb-title">{label}</span>
      <div className="cb-body">
        <div className="cb-ramp" style={{ background: FIELD_GRADIENT }} />
        <div className="cb-ticks">
          {[1, 0.75, 0.5, 0.25, 0].map((f) => <span key={f}>{Math.round(max * f)}</span>)}
        </div>
      </div>
      <span className="cb-unit">{unit}</span>
    </div>
  );
}

// Honest empty state: names the test, says it hasn't been simulated, gives the exact command,
// and offers the fabrics that do have this result.
function NotRun({ test, label, std, id, all, onOpen }) {
  const Icon = TEST_ICON[test];
  const others = all.filter((f) => f.fabric.id !== id && testReady(f, test));
  return (
    <div className="notrun">
      <span className="notrun-icon"><Icon /></span>
      <h2>{label} hasn't been simulated for this fabric yet</h2>
      <p className="muted">The {std} virtual test runs offline with Pinnal's solver (about {test === "drape" ? "25" : "20"} min on this laptop), then appears here.</p>
      <code className="cmd">.venv\Scripts\python.exe scripts\precompute_demo.py {id} --only {test}</code>
      {others.length > 0 && (
        <div className="notrun-others">
          <span className="muted small">Already simulated:</span>
          {others.map((f) => (
            <button key={f.fabric.id} type="button" className="ghost" onClick={() => onOpen(f.fabric.id, test)}>
              <span className="chip" style={{ background: look(f.fabric.id, f.fabric).dye }} aria-hidden="true" />
              {f.fabric.display_name}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function Stat({ label, value, unit, sub }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}{unit && <small>{unit}</small>}</span>
      {sub && <span className="stat-sub">{sub}</span>}
    </div>
  );
}

function CompareBars({ all, viewId, get, fmt, label }) {
  const rows = all.filter((f) => get(f) != null).sort((a, b) => get(b) - get(a));
  if (!rows.length) return null;
  const max = Math.max(...rows.map(get));
  return (
    <div className="compare" aria-label={label}>
      <span className="stat-label">{label}</span>
      {rows.map((f) => (
        <div key={f.fabric.id} className={f.fabric.id === viewId ? "on" : ""}>
          <span>{look(f.fabric.id, f.fabric).short}</span>
          <span className="cbar"><span style={{ width: `${(get(f) / max) * 100}%` }} /></span>
          <span className="num">{fmt(get(f))}</span>
        </div>
      ))}
    </div>
  );
}

function useWickFrame(wk, id) {
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => { if (wk) setI(wk.frames.length - 1); setPlaying(false); }, [id]);
  useEffect(() => {
    if (!playing || !wk) return undefined;
    const t = setInterval(() => setI((k) => {
      if (k >= wk.frames.length - 1) { setPlaying(false); return k; }
      return k + 1;
    }), 140);
    return () => clearInterval(t);
  }, [playing, wk]);
  return { i, setI, playing, setPlaying };
}

// Stretch tab state: pull direction, extension step (scrub / play) and the lazily loaded strip frames.
function useStretch(data, id) {
  const s = data.stretch;
  const [dir, setDir] = useState("wale");
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [chart, setChart] = useState("force");
  const [frames, setFrames] = useState({}); // dir -> frames json | "error"
  const n = s?.[dir]?.extension_pct.length ?? 0;
  useEffect(() => { setI(n ? n - 1 : 0); setPlaying(false); }, [id, dir]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { setFrames({}); }, [id]);
  useEffect(() => {
    const file = s?.[dir]?.frames;
    if (!file || frames[dir]) return;
    let live = true;
    fetch(`${data.asset_base}${file}`).then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((j) => { if (live) setFrames((f) => ({ ...f, [dir]: j })); })
      .catch(() => { if (live) setFrames((f) => ({ ...f, [dir]: "error" })); });
    return () => { live = false; };
  }, [s, dir, frames, data.asset_base]);
  useEffect(() => {
    if (!playing || !n) return undefined;
    const t = setInterval(() => setI((k) => {
      if (k >= n - 1) { setPlaying(false); return k; }
      return k + 1;
    }), 260);
    return () => clearInterval(t);
  }, [playing, n]);
  return { dir, setDir, i, setI, playing, setPlaying, n, chart, setChart, frames: frames[dir] };
}

// Centre of the workspace: editor-style test tabs for the open fabric, the field or chart, and a
// results strip under it (numbers, the all-fabric comparison and what the test means).
export default function Workbench({ data, all, peers = all, tab, onOpen }) {
  const id = data.fabric.id;
  const wk = data.wicking;
  const w = useWickFrame(wk, id);
  const st = useStretch(data, id);
  // The open fabric in both directions; its peers only along the pull being viewed, so the chart
  // stays at five lines however big the catalogue gets.
  const stretchSeries = useMemo(() => peers.filter((f) => f.stretch).flatMap((f) => {
    const mine = f.fabric.id === id;
    return (mine ? ["wale", "course"] : [st.dir]).map((dir) => ({
      name: mine ? dir : `${look(f.fabric.id, f.fabric).tag} ${dir}`,
      x: f.stretch[dir].extension_pct, y: f.stretch[dir].force_per_width_N_per_m,
      dash: dir === "course", faint: !mine,
    }));
  }), [peers, id, st.dir]);
  const wickSeries = useMemo(() => peers.filter((f) => f.wicking).map((f) => ({
    name: look(f.fabric.id, f.fabric).tag,
    x: f.wicking.times_s, y: f.wicking.area_mm2, faint: f.fabric.id !== id,
  })), [peers, id]);

  const [, label, std] = TESTS.find(([k]) => k === tab);
  const notRun = <NotRun test={tab} label={label} std={std} id={id} all={all} onOpen={onOpen} />;
  let body, strip;
  if (tab === "drape") {
    const d = data.drape;
    body = d ? (
      <div className="field-view">
        <DrapeViewer url={`${data.asset_base}${d.glb}`} />
        <ColorBar max={DROP_MAX_MM} unit="mm" label="Drop below disc" />
      </div>
    ) : notRun;
    strip = d && (
      <>
        <Stat label="Drape coefficient" value={d.drape_coefficient_mean.toFixed(2)}
              sub={`± ${d.drape_coefficient_sd.toFixed(2)} over ${d.folds_per_run.length} runs`} />
        <Stat label="Folds per run" value={d.folds_per_run.join(" · ")} />
        <CompareBars all={all} viewId={id} get={(f) => f.drape?.drape_coefficient_mean} fmt={(v) => v.toFixed(2)}
                     label="Drape coefficient, all fabrics" />
        <p className="strip-note">Share of the ring around the 180 mm disc still covered by the fabric's shadow: 1 is stiff and flat, 0 hangs straight down. Cusick test, ISO 9073-9 geometry.</p>
      </>
    );
  } else if (tab === "stretch") {
    const s = data.stretch;
    const c = s?.[st.dir];
    const k = Math.min(st.i, (c?.extension_pct.length ?? 1) - 1);
    const pct = c?.extension_pct[k] ?? 0;
    const hasWidth = c && c.ideal_width_mm && c.poisson_ratio > 0;
    const fSeries = stretchSeries.filter((x) => x.name.endsWith(st.dir));
    body = s ? (
      <div className="stretch-view">
        <div className="stretch-bar">
          <div className="seg" role="radiogroup" aria-label="Pull direction">
            {["wale", "course"].map((d) => (
              <button key={d} type="button" role="radio" aria-checked={st.dir === d} onClick={() => st.setDir(d)}>
                Pull along {d}
              </button>
            ))}
          </div>
          <span className="muted small">EN 14704-1 · {c?.width_mm?.toFixed(0) ?? 50} mm × {c?.gauge_mm?.toFixed(0) ?? 100} mm strip, clamped grips</span>
        </div>
        <div className="stretch-main">
          <div className="strip-stage">
            {st.frames && st.frames !== "error" ? (
              <>
                <StripViewer frames={st.frames} step={k} direction={st.dir} width0={c.width_mm ?? 50} />
                <ColorBar max={NARROW_MAX * 100} unit="%" label="Narrowing" />
              </>
            ) : (
              <p className="muted strip-missing">{st.frames === "error" || !c?.frames
                ? "The strip shape wasn't saved for this run. Re-run the stretch precompute to see it deform."
                : "Loading the simulated strip…"}</p>
            )}
          </div>
          <div className="stretch-charts">
            {hasWidth && (
              <div className="seg small-seg" role="radiogroup" aria-label="Curve">
                {[["force", "Force"], ["width", "Width"]].map(([kk, l]) => (
                  <button key={kk} type="button" role="radio" aria-checked={st.chart === kk} onClick={() => st.setChart(kk)}>{l}</button>
                ))}
              </div>
            )}
            {hasWidth && st.chart === "width" ? (
              <LineChart series={[
                { name: "simulated", x: c.extension_pct, y: c.mid_width_mm },
                { name: `ideal 1 − ${c.poisson_ratio.toFixed(2)}ε`, x: c.extension_pct, y: c.ideal_width_mm, dash: true, faint: true },
              ]} xLabel="Extension (%)" yLabel="Width at mid-gauge (mm)" xMax={60}
                         yMin={Math.floor(Math.min(...c.ideal_width_mm) / 5) * 5 - 5} yMax={c.width_mm ?? 50}
                         width={460} height={260} labelRoom={118} cursorX={pct} />
            ) : (
              <LineChart series={fSeries} xLabel="Extension (%)" yLabel="Force per width (N/m)" xMax={60}
                         yMax={Math.max(...fSeries.flatMap((x) => x.y)) * 1.02} width={460} height={260} labelRoom={118}
                         cursorX={pct} />
            )}
          </div>
        </div>
        <div className="scrub static">
          <button type="button" className="ghost" onClick={() => { if (st.i >= st.n - 1) st.setI(0); st.setPlaying((p) => !p); }}>
            {st.playing ? "Pause" : "Pull"}
          </button>
          <input className="slider" type="range" min={0} max={Math.max(0, st.n - 1)} value={k}
                 onChange={(e) => { st.setPlaying(false); st.setI(Number(e.target.value)); }} aria-label="Extension" />
          <span className="num">{pct}%</span>
        </div>
      </div>
    ) : notRun;
    strip = c && (
      <>
        <Stat label={`Force at ${pct}% · ${st.dir}`} value={c.force_per_width_N_per_m[k].toFixed(0)} unit="N/m" />
        {hasWidth ? (
          <>
            <Stat label="Width at mid-gauge" value={c.mid_width_mm[k].toFixed(1)} unit="mm"
                  sub={`from ${(c.width_mm ?? 50).toFixed(0)} mm · ideal ${c.ideal_width_mm[k].toFixed(1)}`} />
            <Stat label={`Poisson ratio · ${st.dir} pull`} value={c.poisson_ratio.toFixed(2)} sub="assumed, pending measured widths" />
          </>
        ) : (
          <p className="strip-note">This run predates the Poisson model, so the strip doesn't narrow. Re-run the stretch precompute.</p>
        )}
        <p className="strip-note">The grips hold the strip ends at full width while the middle narrows, so it pulls into an hourglass and needs slightly more force than an ideal free strip. The steepening J-curve is the knit: loops straighten first, then the yarn itself stretches.</p>
      </>
    );
  } else if (tab === "wicking") {
    body = wk ? (
      <div className="field-view wick">
        <div className="wick-map">
          <img className="wick-img" src={`${data.asset_base}${wk.frames[w.i]}`}
               alt={`Wet area ${wk.area_mm2[w.i].toFixed(0)} square millimetres after ${wk.times_s[w.i].toFixed(0)} seconds`} />
          <ColorBar max={100} unit="%" label="Saturation" />
        </div>
        <div className="wick-chart">
          <LineChart series={wickSeries} xLabel="Time (s)" yLabel="Wet area (mm²)" xMax={60}
                     yMax={Math.max(...wickSeries.flatMap((x) => x.y)) * 1.02} width={360} height={260} labelRoom={86} />
        </div>
        <div className="scrub">
          <button type="button" className="ghost" onClick={() => { if (w.i >= wk.frames.length - 1) w.setI(0); w.setPlaying((p) => !p); }}>
            {w.playing ? "Pause" : "Play"}
          </button>
          <input className="slider" type="range" min={0} max={wk.frames.length - 1} value={w.i}
                 onChange={(e) => { w.setPlaying(false); w.setI(Number(e.target.value)); }} aria-label="Time since the drop landed" />
          <span className="num">{wk.times_s[w.i].toFixed(0)} s</span>
        </div>
      </div>
    ) : notRun;
    strip = wk && (
      <>
        <Stat label="Wet area" value={wk.area_mm2[w.i].toFixed(0)} unit="mm²" sub={`${wk.times_s[w.i].toFixed(0)} s after a 0.1 mL drop`} />
        <Stat label="Patch, wale × course" value={`${wk.axis_wale_mm[w.i].toFixed(0)} × ${wk.axis_course_mm[w.i].toFixed(0)}`} unit="mm" />
        <p className="strip-note">A faster, wider spread pulls sweat away from one spot and spreads it thin, so it dries sooner. Drop-spread model in the style of AATCC 198 on a 150 mm swatch; drying isn't modelled.</p>
      </>
    );
  } else {
    const rows = data.parameters ?? [];
    const assumed = rows.filter((r) => r.status === "assumed").length;
    body = (
      <div className="table-view">
        <table className="sources">
          <thead><tr><th>Parameter</th><th>Value</th><th>Status</th><th>Source</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name}>
                <td>{r.name.replaceAll("_", " ")}</td>
                <td className="num">{Number(r.value).toPrecision(3)} {r.unit}</td>
                <td><span className={`status ${r.status}`}>{r.status}</span></td>
                <td className="src">{r.source}
                  {r.citation ? (
                    <details className="cite">
                      <summary>{r.citation.document?.authors?.split(",")[0]} {r.citation.document?.year}, p. {r.citation.page}: “{r.citation.quote}”</summary>
                      <p className="small muted">{r.citation.quoted_number} × {Number(r.citation.factor).toPrecision(4)} = {Number(r.value).toPrecision(3)} {r.unit}. {r.citation.derivation}</p>
                      <pre className="passage">{r.citation.passage}</pre>
                    </details>
                  ) : <span className="small muted"> · No passage in the corpus states this value.</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
    strip = (
      <>
        <Stat label="Numbers behind this fabric" value={rows.length} />
        <Stat label="Assumed, pending lab data" value={assumed} sub="placeholders within published ranges" />
        <p className="strip-note">The language model supplied none of these. It only read your request. Measured Tiruppur swatches (EN 14704-1, ASTM D1388, ISO 9073-9) replace the assumed rows in calibration.</p>
      </>
    );
  }

  return (
    <section className="viewport" aria-label={`${data.fabric.display_name}: ${label}`}>
      <div className="editor-tabs" role="tablist" aria-label="Virtual tests">
        {TESTS.map(([k, l]) => {
          const Icon = TEST_ICON[k];
          const ready = testReady(data, k);
          return (
            <button key={k} type="button" role="tab" className={`etab${ready ? "" : " empty"}`} aria-selected={tab === k}
                    onClick={() => onOpen(id, k)}>
              <Icon /><span>{l}</span>{!ready && <span className="etab-flag">not run</span>}
            </button>
          );
        })}
        <span className="etab-fill" />
      </div>
      <div className="crumbs">
        <span className="chip" style={{ background: look(id, data.fabric).dye }} aria-hidden="true" />
        <h1>{data.fabric.display_name}</h1>
        <span className="muted num">{look(id, data.fabric).code} · {data.fabric.gsm} GSM</span>
        <span className="muted">›</span>
        <span>{label}</span><span className="muted small">{std}</span>
      </div>
      <div className="vp-body">{body}</div>
      {strip && <div className={`strip strip-${tab}`} aria-label="Results">{strip}</div>}
    </section>
  );
}
