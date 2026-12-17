import { useEffect, useRef, useState } from "react";
import { SpecList } from "./Panel.jsx";
import { SendIcon } from "./Icons.jsx";
import { look, SAMPLE_QUERIES } from "../lib.js";

function Steps({ elapsed, count }) {
  return (
    <ol className="steps" aria-live="polite">
      <li className="now"><span className="dot" />Reading your request with the local language model · <span className="num">{elapsed}s</span></li>
      <li><span className="dot" />Checking the spec against Pinnal's schema</li>
      <li><span className="dot" />Ranking it against {count ? `all ${count}` : "the"} catalogue fabrics</li>
    </ol>
  );
}

// The full ranking lives in the Explorer; here, only the best match and why it won.
function Match({ result, viewing, onView }) {
  const best = result.ranking[0];
  if (!best) return <p className="muted small">{result.note}</p>;
  const others = result.ranking.length - 1;
  return (
    <div className="match">
      <h3>Best match</h3>
      <button type="button" className={`rank top${viewing === best.fabric_id ? " on" : ""}`}
              onClick={() => onView(best.fabric_id)} aria-pressed={viewing === best.fabric_id}>
        <span className="chip" style={{ background: look(best.fabric_id).dye }} aria-hidden="true" />
        <span className="rank-name">{best.display_name}</span>
        <span className="num">{best.score.toFixed(2)}</span>
        <span className="meter" aria-hidden="true"><span style={{ width: `${Math.max(0, Math.min(1, best.score)) * 100}%` }} /></span>
      </button>
      {best.reasons?.length > 0 && (
        <ul className="reasons">{best.reasons.map((x) => <li key={x}>{x}</li>)}</ul>
      )}
      {others > 0 && <p className="muted small">{others} more ranked in the Explorer.</p>}
      <p className="muted small">{result.note}</p>
    </div>
  );
}

function Turn({ t, count, latest, viewing, onView, onEdit, onSample }) {
  return (
    <li className="turn">
      <div className="msg you"><span className="who">You</span><p>{t.query}</p></div>
      <div className="msg pinnal" aria-live={latest ? "polite" : undefined}>
        <span className="who">Pinnal</span>
        {t.phase === "reading" && <Steps elapsed={t.elapsed} count={count} />}
        {t.phase === "matched" && t.result && (
          <>
            <div className="spec-card">
              <h3>Spec read from your request</h3>
              <SpecList spec={t.result.spec} onEdit={latest ? onEdit : null} />
              {latest && <p className="muted small">Edit the spec to re-match instantly, without the language model.</p>}
            </div>
            <Match result={t.result} viewing={viewing} onView={onView} />
          </>
        )}
        {t.phase === "followup" && (
          <>
            <p className="followup">{t.message}</p>
            <p className="muted small">Your request didn't say what the fabric is for or how it should behave, so there's nothing to match yet.</p>
            {latest && <div className="samples">{SAMPLE_QUERIES.slice(0, 3).map((s) => <button key={s} type="button" className="sample" onClick={() => onSample(s)}>{s}</button>)}</div>}
          </>
        )}
        {(t.phase === "invalid" || t.phase === "error") && (
          <div className="slip" role="alert">
            <h3>{t.phase === "invalid" ? "Spec check failed" : "Couldn't reach Pinnal"}</h3>
            <p>{t.phase === "invalid"
              ? "The model's reply failed Pinnal's spec check twice, so nothing was matched. That's the guardrail working. Rephrase and try again."
              : "The local API or language model isn't responding. Start the API and Ollama, then try again."}</p>
            <p className="mono-msg">{t.message}</p>
          </div>
        )}
      </div>
    </li>
  );
}

// Threaded copilot: each request stays in the thread with the spec it became and the match it
// produced. Only the latest spec is editable (an edit re-matches through /api/match, no LLM).
export default function Copilot({ thread, busy, onSubmit, onEdit, viewing, onView, health, count }) {
  const [draft, setDraft] = useState("");
  const end = useRef(null);
  const input = useRef(null);
  useEffect(() => { end.current?.scrollIntoView({ block: "end", behavior: "smooth" }); }, [thread.length, thread.at(-1)?.phase]);

  const send = (text) => {
    const q = (text ?? draft).trim();
    if (!q || busy) return;
    onSubmit(q);
    setDraft("");
  };

  return (
    <aside className="copilot" aria-label="Copilot">
      <div className="pane-head">
        <h2>Copilot</h2>
        <span className="muted small">request → spec → match</span>
      </div>
      <div className="thread">
        {thread.length === 0 ? (
          <div className="intro">
            <h3>Describe the garment</h3>
            <p>A local language model turns your words into a spec. Pinnal ranks {count ? `its ${count}` : "its"} pre-simulated Tiruppur knits against it and opens the physics of the best match.</p>
            <p className="muted">The model never supplies physics numbers. Every value traces to the solver and the parameter table.</p>
            <div className="samples">
              {SAMPLE_QUERIES.map((s) => <button key={s} type="button" className="sample" onClick={() => send(s)}>{s}</button>)}
            </div>
          </div>
        ) : (
          <ol className="turns">
            {thread.map((t, i) => (
              <Turn key={t.id} t={t} count={count} latest={i === thread.length - 1} viewing={viewing} onView={onView}
                    onEdit={onEdit} onSample={send} />
            ))}
          </ol>
        )}
        <div ref={end} />
      </div>
      <form className="composer" onSubmit={(e) => { e.preventDefault(); send(); }}>
        <textarea ref={input} value={draft} onChange={(e) => setDraft(e.target.value)} maxLength={1000} rows={2}
                  placeholder={thread.length ? "Ask for another fabric…" : "e.g. sweat-resistant fabric for sportswear"}
                  aria-label="Fabric request" disabled={busy}
                  onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }} />
        <button className="btn send" type="submit" disabled={busy || !draft.trim()} aria-label="Match fabric">
          {busy ? "Reading…" : <><span>Match</span><SendIcon /></>}
        </button>
      </form>
      {health && !health.llm_ready && (
        <p className="composer-note small">Start Ollama to read new requests. Browsing the fabrics on the left works without it.</p>
      )}
    </aside>
  );
}
