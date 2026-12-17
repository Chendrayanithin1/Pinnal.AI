import { useState } from "react";

const short = (h) => (h ? `${h.slice(0, 10)}…` : "–");

// Bottom panel: a run log of what the app actually did (API calls, model timings, matches) and the
// provenance of the fabric on screen, so every result can be traced to inputs and code.
export default function Console({ log, data, onClose }) {
  const [tab, setTab] = useState("log");
  const prov = data?.provenance;
  const params = data?.parameters ?? [];
  const counts = params.reduce((m, r) => ({ ...m, [r.status]: (m[r.status] ?? 0) + 1 }), {});
  return (
    <section className="console" aria-label="Console">
      <div className="console-head">
        <div className="console-tabs" role="tablist">
          {[["log", "Run log"], ["prov", "Provenance"]].map(([k, l]) => (
            <button key={k} type="button" role="tab" aria-selected={tab === k} className="ctab" onClick={() => setTab(k)}>{l}</button>
          ))}
        </div>
        <button type="button" className="ghost small-btn" onClick={onClose}>Hide <kbd>Ctrl J</kbd></button>
      </div>
      <div className="console-body">
        {tab === "log" ? (
          <ol className="log">
            {log.length === 0 && <li className="muted">Nothing yet.</li>}
            {log.map((e) => (
              <li key={e.id} className={`log-${e.level}`}>
                <span className="num t">{e.time}</span>
                <span className="lvl">{e.level}</span>
                <span className="m">{e.text}</span>
              </li>
            ))}
          </ol>
        ) : !prov ? <p className="muted">Select a fabric to see where its results came from.</p> : (
          <dl className="prov">
            <dt>Fabric</dt><dd>{data.fabric.display_name} <span className="num muted">({data.fabric.id})</span></dd>
            <dt>Code</dt><dd className="num">{short(prov.git_commit)}{prov.git_dirty ? " (uncommitted changes)" : ""}</dd>
            {Object.entries(prov.inputs_sha256 ?? {}).map(([k, v]) => (
              <span key={k} className="contents"><dt>Input · {k}</dt><dd className="num" title={v}>sha256 {short(v)}</dd></span>
            ))}
            <dt>Versions</dt><dd className="num">{Object.entries(prov.versions ?? {}).map(([k, v]) => `${k} ${v}`).join(" · ")}</dd>
            <dt>Determinism</dt><dd>{prov.deterministic}</dd>
            <dt>Parameters</dt>
            <dd>{params.length} total · {Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(" · ")}</dd>
          </dl>
        )}
      </div>
    </section>
  );
}
