import { useEffect, useState } from "react";
import { Chevron } from "./Icons.jsx";
import { look as lookOf } from "../lib.js";

export const TESTS = [["drape", "Drape", "ISO 9073-9"], ["stretch", "Stretch", "EN 14704-1"],
                      ["wicking", "Wicking", "AATCC 198"], ["sources", "Sources", "parameters"]];

export function testReady(data, key) {
  return key === "sources" ? Boolean(data?.parameters?.length) : Boolean(data?.[key]);
}

// The open fabric's tests live in the workbench tabs, so the explorer lists fabrics only.
// Before any request it stays quiet: a prompt, with the catalogue folded away. After a
// request it shows the ranked matches (top few, the rest one click away).
const TOP_N = 5;

function FabricRow({ id, d, c, active, best, score, loaded, onOpen }) {
  const look = lookOf(id, c);
  const missing = !d && loaded;
  return (
    <li>
      <button type="button" className={`node fabric-node${active ? " on" : ""}${best ? " best" : ""}`}
              aria-current={active ? "page" : undefined} onClick={() => onOpen(id)}>
        <span className="chip" style={{ background: look.dye }} aria-hidden="true" />
        <span className="node-text">
          <span className="node-name">{d?.fabric.display_name ?? c?.display_name ?? look.short}</span>
          <span className="node-meta num">{look.code}{c ? ` · ${c.gsm} GSM` : ""}{missing ? " · not simulated yet" : ""}</span>
        </span>
        {score != null && <span className={`score num${best ? " top" : ""}`}>{score.toFixed(2)}</span>}
      </button>
    </li>
  );
}

export default function Explorer({ order, fabrics, catalog = [], loaded, active, onOpen, scores, bestId, query }) {
  const [browse, setBrowse] = useState(false); // before a request: catalogue folded
  const [showAll, setShowAll] = useState(false); // after a request: only the top matches
  useEffect(() => { setShowAll(false); }, [query]);
  const meta = Object.fromEntries(catalog.map((f) => [f.id, f]));
  const ranked = Boolean(scores);
  const row = (id) => (
    <FabricRow key={id} id={id} d={fabrics[id]} c={meta[id]} active={active === id} best={bestId === id}
               score={scores?.[id]} loaded={loaded} onOpen={onOpen} />
  );

  let body;
  if (!ranked) {
    body = (
      <>
        <div className="explorer-empty">
          <h3>No request yet</h3>
          <p>Describe the garment in Copilot. The fabrics that fit it appear here, ranked.</p>
        </div>
        <button type="button" className="node browse-toggle" aria-expanded={browse} onClick={() => setBrowse((v) => !v)}>
          <Chevron open={browse} /><span>Browse all {order.length} fabrics</span>
        </button>
        {browse && <ul className="tree">{order.map(row)}</ul>}
      </>
    );
  } else {
    const top = order.slice(0, TOP_N);
    // keep the fabric being viewed visible even when it ranks below the cut
    const shown = showAll ? order : active && !top.includes(active) && order.includes(active) ? [...top, active] : top;
    const hidden = order.length - shown.length;
    body = (
      <>
        <p className="ranked-for small"><span className="muted">Ranked for</span> “{query}”</p>
        <ul className="tree">{shown.map(row)}</ul>
        {(hidden > 0 || showAll) && order.length > TOP_N && (
          <button type="button" className="node browse-toggle" aria-expanded={showAll} onClick={() => setShowAll((v) => !v)}>
            <Chevron open={showAll} /><span>{showAll ? `Show top ${TOP_N}` : `Show all ${order.length} (${hidden} more)`}</span>
          </button>
        )}
      </>
    );
  }

  return (
    <nav className="explorer" aria-label="Fabric explorer">
      <div className="pane-head"><h2>Explorer</h2><span className="muted small">{ranked ? "matches" : `${order.length} in catalogue`}</span></div>
      {body}
      <p className="explorer-note small muted">Results are simulated offline with Pinnal's verified solver and load instantly here.</p>
    </nav>
  );
}
