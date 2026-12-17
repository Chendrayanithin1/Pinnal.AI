import { END_USE_LABEL, PROPERTY_LABEL, fibreText } from "../lib.js";

function Remove({ label, onClick }) {
  return (
    <button type="button" className="icon-btn" aria-label={label} onClick={onClick}>
      <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
        <path d="M1.5 1.5 8.5 8.5M8.5 1.5 1.5 8.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      </svg>
    </button>
  );
}

// The extracted spec as a structured list. Wanted properties are editable (level, remove,
// add); every edit re-matches through /api/match without calling the language model.
export function SpecList({ spec, onEdit }) {
  const editable = typeof onEdit === "function"; // earlier turns in the thread are read-only
  const setWanted = (wanted) => onEdit({ ...spec, wanted });
  const missing = Object.keys(PROPERTY_LABEL).filter((p) => !(p in spec.wanted));
  return (
    <dl className="spec">
      <dt>End use</dt>
      <dd>{END_USE_LABEL[spec.end_use] ?? spec.end_use}</dd>
      <dt>Wanted</dt>
      <dd className="props">
        {Object.keys(spec.wanted).length === 0 && <span className="muted">none stated</span>}
        {Object.entries(spec.wanted).map(([p, lvl]) => (editable ? (
          <span key={p} className={`prop${lvl < 1 ? " nice" : ""}`}>
            <button type="button" className="prop-level" title="Switch essential / nice to have"
                    onClick={() => setWanted({ ...spec.wanted, [p]: lvl < 1 ? 1.0 : 0.5 })}>
              {PROPERTY_LABEL[p]} <em>{lvl < 1 ? "nice" : "essential"}</em>
            </button>
            <Remove label={`Remove ${PROPERTY_LABEL[p]}`}
                    onClick={() => { const w = { ...spec.wanted }; delete w[p]; setWanted(w); }} />
          </span>
        ) : (
          <span key={p} className={`prop static${lvl < 1 ? " nice" : ""}`}>
            {PROPERTY_LABEL[p]} <em>{lvl < 1 ? "nice" : "essential"}</em>
          </span>
        )))}
        {editable && missing.length > 0 && (
          <select className="add" value="" aria-label="Add a wanted property"
                  onChange={(e) => e.target.value && setWanted({ ...spec.wanted, [e.target.value]: 1.0 })}>
            <option value="">Add property</option>
            {missing.map((p) => <option key={p} value={p}>{PROPERTY_LABEL[p]}</option>)}
          </select>
        )}
      </dd>
      {spec.prefer_fibres.length > 0 && <><dt>Prefer fibre</dt><dd>{spec.prefer_fibres.join(", ")}</dd></>}
      {spec.avoid_fibres.length > 0 && <><dt>Avoid fibre</dt><dd>{spec.avoid_fibres.join(", ")}</dd></>}
      {spec.prefer_structure && <><dt>Structure</dt><dd>{spec.prefer_structure.replace("_", " ")}</dd></>}
      {(spec.gsm_min != null || spec.gsm_max != null) && (
        <><dt>GSM</dt><dd className="num">{spec.gsm_min ?? "–"} to {spec.gsm_max ?? "–"}</dd></>
      )}
    </dl>
  );
}

// The catalogue, ranked when there is a match. Selecting a row shows its simulated results.
export function FabricList({ rows, viewing, onView, bestId }) {
  return (
    <ul className="fabrics" aria-label="Pre-simulated fabrics">
      {rows.map((r) => (
        <li key={r.id}>
          <button type="button" className={`fabric${viewing === r.id ? " on" : ""}${bestId === r.id ? " best" : ""}`}
                  aria-pressed={viewing === r.id} onClick={() => onView(r.id)}>
            <span className="fabric-top">
              <span className="fabric-name">{r.name}</span>
              {r.score != null && <span className="num">{r.score.toFixed(2)}</span>}
            </span>
            {r.score != null && (
              <span className="meter" aria-hidden="true"><span style={{ width: `${Math.max(0, Math.min(1, r.score)) * 100}%` }} /></span>
            )}
            <span className="fabric-meta">{r.gsm} GSM · {r.structure.replace("_", " ")} · {fibreText(r.fibre)}</span>
            {bestId === r.id && <span className="badge">Best match</span>}
            {bestId === r.id && r.reasons?.length > 0 && (
              <ul className="reasons">{r.reasons.map((x) => <li key={x}>{x}</li>)}</ul>
            )}
          </button>
        </li>
      ))}
    </ul>
  );
}
