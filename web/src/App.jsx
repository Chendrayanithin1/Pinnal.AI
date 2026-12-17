import { useCallback, useEffect, useRef, useState } from "react";
import Explorer, { TESTS, testReady } from "./components/Explorer.jsx";
import Copilot from "./components/Copilot.jsx";
import Console from "./components/Console.jsx";
import Workbench from "./components/Workbench.jsx";
import { PanelIcon } from "./components/Icons.jsx";
import { api } from "./lib.js";

// Line charts compare the open fabric with this many others (top matches, else catalogue order);
// more than ~4 lines on one chart stops being readable. Bars show every fabric.
const PEERS = 3;
const clock = () => new Date().toLocaleTimeString([], { hour12: false });

// The first test with a result, so a fabric never opens on an empty tab when it has something.
const firstReady = (d) => TESTS.map(([k]) => k).find((k) => testReady(d, k)) ?? "drape";

export default function App() {
  const [fabrics, setFabrics] = useState({}); // id -> precomputed summary
  const [loaded, setLoaded] = useState(false); // fabric list request settled (ok or failed)
  const [health, setHealth] = useState(null);
  const [catalog, setCatalog] = useState([]); // /api/fabrics: every catalogue fabric, precomputed or not
  const [viewing, setViewing] = useState(null);
  const [tab, setTab] = useState(null);
  const [thread, setThread] = useState([]); // {id, query, phase, result, message, elapsed}
  const [log, setLog] = useState([]);
  const [consoleOpen, setConsoleOpen] = useState(false);
  const seq = useRef(0);

  const note = useCallback((text, level = "info") => {
    seq.current += 1;
    const id = seq.current;
    setLog((l) => [...l.slice(-199), { id, time: clock(), level, text }]);
  }, []);
  const patchTurn = (id, patch) => setThread((th) => th.map((t) => (t.id === id ? { ...t, ...patch } : t)));

  const booted = useRef(false);
  useEffect(() => {
    if (booted.current) return; // StrictMode runs effects twice in dev; load (and log) once
    booted.current = true;
    api.health().then((h) => { setHealth(h); note(h.llm_ready ? `Model ready: ${h.model} (local)` : "Model offline: start Ollama to read requests", h.llm_ready ? "info" : "warn"); })
      .catch(() => { setHealth({ llm_ready: false }); note("API not reachable at /api/health", "error"); });
    api.fabrics()
      .then((list) => {
        setCatalog(list);
        setViewing((v) => v ?? list.find((f) => f.precomputed)?.id ?? list[0]?.id ?? null);
        const pending = list.filter((f) => !f.precomputed);
        if (pending.length) note(`Not precomputed yet: ${pending.map((f) => f.display_name).join(", ")}`, "warn");
        return list;
      })
      .then((list) => Promise.all(list.filter((f) => f.precomputed).map((f) => api.fabric(f.id).catch(() => null))))
      .then((rows) => {
        const map = Object.fromEntries(rows.filter(Boolean).map((r) => [r.fabric.id, r]));
        setFabrics(map);
        Object.values(map).forEach((d) => {
          const missing = TESTS.filter(([k]) => !testReady(d, k)).map(([, l]) => l.toLowerCase());
          note(`${d.fabric.display_name}: loaded${missing.length ? `, not simulated yet: ${missing.join(", ")}` : ", all tests ready"}`,
               missing.length ? "warn" : "info");
        });
      })
      .catch((e) => note(`Couldn't load fabrics: ${e.message}`, "error"))
      .finally(() => setLoaded(true));
  }, [note]);

  // Ctrl+J toggles the console, as in code editors
  useEffect(() => {
    const k = (e) => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "j") { e.preventDefault(); setConsoleOpen((o) => !o); } };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, []);

  const busy = thread.at(-1)?.phase === "reading";
  useEffect(() => {
    if (!busy) return undefined;
    const id = thread.at(-1).id;
    const t = setInterval(() => setThread((th) => th.map((x) => (x.id === id ? { ...x, elapsed: x.elapsed + 1 } : x))), 1000);
    return () => clearInterval(t);
  }, [busy]); // eslint-disable-line react-hooks/exhaustive-deps

  const open = (id, k) => { setViewing(id); setTab(k ?? null); };

  async function submit(q) {
    seq.current += 1;
    const id = `t${seq.current}`;
    setThread((th) => [...th, { id, query: q, phase: "reading", elapsed: 0 }]);
    note(`Request sent to the local model: "${q.slice(0, 80)}${q.length > 80 ? "…" : ""}"`);
    try {
      const r = await api.query(q);
      if (r.status === "matched") {
        patchTurn(id, { phase: "matched", result: r });
        open(r.best, null);
        note(`Spec valid after ${r.attempts} attempt${r.attempts === 1 ? "" : "s"} (${r.seconds} s). Best match: ${r.ranking[0].display_name}, score ${r.ranking[0].score.toFixed(2)}`);
      } else if (r.status === "followup") {
        patchTurn(id, { phase: "followup", message: r.question });
        note(`Request too vague; asked a follow-up (${r.seconds} s)`, "warn");
      } else {
        const msg = r.errors?.join("; ") || "The model's reply did not pass the spec check.";
        patchTurn(id, { phase: "invalid", message: msg });
        note(`Spec check failed after ${r.attempts} attempts: ${msg}`, "error");
      }
    } catch (e) {
      patchTurn(id, { phase: "error", message: e.message });
      note(`Request failed: ${e.message}`, "error");
    }
  }

  async function editSpec(spec) {
    const last = thread.at(-1);
    try {
      const r = await api.match(spec);
      if (r.status === "matched") {
        patchTurn(last.id, { result: r });
        open(r.best, tab);
        note(`Spec edited; re-matched without the model. Best: ${r.ranking[0].display_name} (${r.ranking[0].score.toFixed(2)})`);
      }
    } catch (e) {
      note(`Re-match failed: ${e.message}`, "error");
    }
  }

  const ids = catalog.map((f) => f.id);
  const all = ids.map((id) => fabrics[id]).filter(Boolean);
  const view = fabrics[viewing];
  const activeTab = tab && view ? tab : view ? firstReady(view) : "drape";
  const latestTurn = [...thread].reverse().find((t) => t.phase === "matched");
  const latest = latestTurn?.result;
  const scores = latest ? Object.fromEntries(latest.ranking.map((m) => [m.fabric_id, m.score])) : null;
  const order = latest ? latest.ranking.map((m) => m.fabric_id) : ids;
  const peers = [view, ...order.filter((id) => id !== viewing).map((id) => fabrics[id]).filter(Boolean).slice(0, PEERS)]
    .filter(Boolean);
  const readyCount = (k) => all.filter((d) => testReady(d, k)).length;

  return (
    <div className="app">
      <header className="titlebar">
        <div className="wordmark"><strong>Pinnal<span>.AI</span></strong></div>
        <span className="tagline muted">Knitted-fabric simulation workspace</span>
      </header>

      <main className="workspace">
        <Explorer order={order} fabrics={fabrics} catalog={catalog} loaded={loaded} active={viewing} tab={activeTab} onOpen={open}
                  scores={scores} bestId={latest?.best} query={latestTurn?.query} />
        <div className="center">
          {view ? <Workbench data={view} all={all} peers={peers} tab={activeTab} onOpen={open} /> : (
            <section className="viewport"><div className="notrun">
              {loaded ? <><h2>Couldn't load this fabric's results</h2>
                <p className="muted">The local API didn't return them. Start it with <code>python -m uvicorn pinnal.api.app:app --port 8000 --app-dir src</code>, then reload. The console (Ctrl J) shows the error.</p></>
                : <p className="muted">Loading precomputed results…</p>}
            </div></section>
          )}
          {consoleOpen && <Console log={log} data={view} onClose={() => setConsoleOpen(false)} />}
        </div>
        <Copilot thread={thread} busy={busy} onSubmit={submit} onEdit={editSpec} viewing={viewing}
                 onView={(id) => open(id, tab)} health={health} count={catalog.length} />
      </main>

      <footer className="statusbar">
        <span className={`sb-item llm-state${health?.llm_ready ? " ok" : ""}`}>
          <span className="led" aria-hidden="true" />
          {health === null ? "Checking model" : health.llm_ready ? `${health.model} · local` : "Model offline"}
        </span>
        {TESTS.slice(0, 3).map(([k, l]) => (
          <span key={k} className="sb-item">{l} <span className="num">{readyCount(k)}/{ids.length}</span></span>
        ))}
        <span className="sb-item muted">Simulated offline · no internet</span>
        <button type="button" className={`sb-btn${consoleOpen ? " on" : ""}`} onClick={() => setConsoleOpen((o) => !o)}
                aria-pressed={consoleOpen}>
          <PanelIcon /> Console{log.some((e) => e.level === "error") ? <span className="sb-err" aria-label="has errors" /> : null}
          <kbd>Ctrl J</kbd>
        </button>
      </footer>
    </div>
  );
}
