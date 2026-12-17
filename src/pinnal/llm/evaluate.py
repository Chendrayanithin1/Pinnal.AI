"""Score model predictions against the gold test set (base vs few-shot vs LoRA).

Predictions come from the Colab notebook as JSONL rows {"id", "arm", "output", "latency_s"},
where `output` is the raw generated text. Scoring happens here, locally, with Pinnal's own
validator and matcher, so every arm is judged by identical code.

Metrics per arm (all over the full test set unless noted):
- valid_json:        output parses and passes the strict spec validator
- exact_spec:        the whole normalised spec equals gold
- end_use_acc:       end_use category correct
- wanted_f1:         F1 over the set of wanted attributes (level ignored)
- wanted_level_acc:  over correctly found attributes, share with the right level (1.0 / 0.5)
- fibre_acc:         prefer_fibres and avoid_fibres both exactly right
- structure_acc:     prefer_structure exactly right
- gsm_acc:           both GSM bounds within +-5 of gold (null must be null)
- followup_f1:       F1 for detecting vague requests (needs_followup)
- fabric_top1:       on non-vague gold rows, the matcher picks the same fabric from the
                     predicted spec as from the gold spec (the metric the demo depends on);
                     an invalid output counts as wrong
- latency_p50_s, latency_p90_s: per query, from the notebook's own timing
Invalid outputs count as wrong for every field metric.

Also reported: per-arm efficiency (from stats_<arm>.json), an error taxonomy, and a paired
exact McNemar test on the fabric pick for every pair of arms (same queries, so paired).

Usage: python -m pinnal.llm.evaluate data/llm/test.jsonl results/llm        (folder of pred_*/stats_*)
       python -m pinnal.llm.evaluate data/llm/test.jsonl results/llm/predictions.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ..catalog import load_catalog
from ..match import rank
from .spec_format import parse_model_output, to_match_spec

ROOT = Path(__file__).resolve().parents[3]
METRICS = ("valid_json", "exact_spec", "end_use_acc", "wanted_f1", "wanted_level_acc", "fibre_acc",
           "structure_acc", "gsm_acc", "followup_f1", "fabric_top1")


def _f1(tp, fp, fn):
    return 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def _gsm_ok(p, g):
    return (p is None and g is None) or (p is not None and g is not None and abs(p - g) <= 5)


def score_arm(gold: list[dict], preds: dict[str, dict], catalog=None) -> dict:
    cat = catalog or load_catalog()
    tot = {m: 0.0 for m in METRICS}
    w_tp = w_fp = w_fn = 0
    lvl_ok = lvl_n = 0
    f_tp = f_fp = f_fn = 0
    top1_ok = top1_n = 0
    lat, per_row, errors = [], [], {}
    for g in gold:
        p = preds.get(g["id"])
        spec, errs = parse_model_output(p["output"]) if p else (None, ["missing prediction"])
        gs = g["spec"]
        if p and p.get("latency_s") is not None:
            lat.append(p["latency_s"])
        row = {"id": g["id"], "valid": spec is not None}
        if spec is None:
            key = errs[0].split(":")[0] if errs else "invalid"
            errors[key] = errors.get(key, 0) + 1
            w_fn += len(gs["wanted"])
            if gs["needs_followup"]:
                f_fn += 1
            if not gs["needs_followup"]:
                top1_n += 1
            per_row.append(row)
            continue
        tot["valid_json"] += 1
        tot["exact_spec"] += spec == gs
        tot["end_use_acc"] += spec["end_use"] == gs["end_use"]
        ps, gset = set(spec["wanted"]), set(gs["wanted"])
        w_tp += len(ps & gset)
        w_fp += len(ps - gset)
        w_fn += len(gset - ps)
        for a in ps & gset:
            lvl_n += 1
            lvl_ok += spec["wanted"][a] == gs["wanted"][a]
        tot["fibre_acc"] += spec["prefer_fibres"] == gs["prefer_fibres"] and spec["avoid_fibres"] == gs["avoid_fibres"]
        tot["structure_acc"] += spec["prefer_structure"] == gs["prefer_structure"]
        tot["gsm_acc"] += _gsm_ok(spec["gsm_min"], gs["gsm_min"]) and _gsm_ok(spec["gsm_max"], gs["gsm_max"])
        if spec["needs_followup"] and gs["needs_followup"]:
            f_tp += 1
        elif spec["needs_followup"]:
            f_fp += 1
        elif gs["needs_followup"]:
            f_fn += 1
        if not gs["needs_followup"]:
            top1_n += 1
            got = None if spec["needs_followup"] else rank(to_match_spec(spec), cat)[0].fabric_id
            ok = got == g["gold_fabric"]
            top1_ok += ok
            row["fabric"], row["fabric_ok"] = got, ok
        per_row.append(row)
    n = len(gold)
    out = {m: tot[m] / n for m in ("valid_json", "exact_spec", "end_use_acc", "fibre_acc", "structure_acc", "gsm_acc")}
    out["wanted_f1"] = _f1(w_tp, w_fp, w_fn)
    out["wanted_level_acc"] = lvl_ok / lvl_n if lvl_n else 0.0
    out["followup_f1"] = _f1(f_tp, f_fp, f_fn)
    out["fabric_top1"] = top1_ok / top1_n if top1_n else 0.0
    out["n"] = n
    out["latency_p50_s"] = float(np.percentile(lat, 50)) if lat else None
    out["latency_p90_s"] = float(np.percentile(lat, 90)) if lat else None
    out["invalid_reasons"] = errors
    out["_rows"] = per_row
    return out


def bootstrap_ci(rows: list[dict], key: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval for a per-row boolean metric (e.g. fabric_ok), so the slides can
    show how uncertain a difference between arms is with 200 test queries."""
    vals = np.array([r[key] for r in rows if key in r], float)
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_exact(a_ok: list[bool], b_ok: list[bool]) -> dict:
    """Paired exact McNemar test on the same queries: does arm A get the fabric right where B
    gets it wrong more often than the reverse? Uses only discordant pairs (binomial, p = 0.5),
    two-sided."""
    from math import comb

    b = sum(1 for x, y in zip(a_ok, b_ok) if x and not y)  # A right, B wrong
    c = sum(1 for x, y in zip(a_ok, b_ok) if y and not x)  # B right, A wrong
    n = b + c
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    k = min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)
    return {"a_only": b, "b_only": c, "p_value": p}


def error_taxonomy(gold: list[dict], preds: dict[str, dict]) -> dict:
    """What kind of mistakes an arm makes, counted per query (a query can have several)."""
    cats = {"invalid_output": 0, "wrong_end_use": 0, "missed_wanted_property": 0, "extra_wanted_property": 0,
            "wrong_level": 0, "fibre_error": 0, "missed_fibre_exclusion": 0, "structure_error": 0, "gsm_error": 0,
            "false_followup": 0, "missed_followup": 0}
    for g in gold:
        p = preds.get(g["id"])
        spec, _ = parse_model_output(p["output"]) if p else (None, [])
        gs = g["spec"]
        if spec is None:
            cats["invalid_output"] += 1
            continue
        cats["wrong_end_use"] += spec["end_use"] != gs["end_use"]
        cats["missed_wanted_property"] += bool(set(gs["wanted"]) - set(spec["wanted"]))
        cats["extra_wanted_property"] += bool(set(spec["wanted"]) - set(gs["wanted"]))
        cats["wrong_level"] += any(spec["wanted"][a] != gs["wanted"][a] for a in set(spec["wanted"]) & set(gs["wanted"]))
        cats["fibre_error"] += spec["prefer_fibres"] != gs["prefer_fibres"] or spec["avoid_fibres"] != gs["avoid_fibres"]
        cats["missed_fibre_exclusion"] += bool(set(gs["avoid_fibres"]) - set(spec["avoid_fibres"]))
        cats["structure_error"] += spec["prefer_structure"] != gs["prefer_structure"]
        cats["gsm_error"] += not (_gsm_ok(spec["gsm_min"], gs["gsm_min"]) and _gsm_ok(spec["gsm_max"], gs["gsm_max"]))
        cats["false_followup"] += spec["needs_followup"] and not gs["needs_followup"]
        cats["missed_followup"] += gs["needs_followup"] and not spec["needs_followup"]
    return cats


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_predictions(path) -> tuple[dict[str, dict[str, dict]], dict[str, dict]]:
    """A single predictions .jsonl, or a folder of pred_<arm>.jsonl (+ stats_<arm>.json)."""
    path = Path(path)
    files = sorted(path.glob("pred_*.jsonl")) if path.is_dir() else [path]
    if path.is_dir() and (path / "predictions.jsonl").exists():
        files.append(path / "predictions.jsonl")
    by_arm: dict[str, dict[str, dict]] = {}
    for f in files:
        for p in load_jsonl(f):
            by_arm.setdefault(p["arm"], {})[p["id"]] = p
    stats = {}
    if path.is_dir():
        for f in sorted(path.glob("stats_*.json")):
            s = json.loads(f.read_text(encoding="utf-8"))
            stats[s.get("arm", f.stem[6:])] = s
    return by_arm, stats


ARM_ORDER = ("base_zero_shot", "base_few_shot", "prompt_tuning", "ia3", "qlora_r16", "dora_r16", "qlora_r64",
             "lora_zero_shot")


def evaluate(test_path, pred_path) -> dict:
    gold = load_jsonl(test_path)
    by_arm, stats = load_predictions(pred_path)
    by_arm = dict(sorted(by_arm.items(), key=lambda kv: (ARM_ORDER.index(kv[0]) if kv[0] in ARM_ORDER else 99, kv[0])))
    cat = load_catalog()
    report = {}
    for arm, preds in by_arm.items():
        s = score_arm(gold, preds, cat)
        s["fabric_top1_ci95"] = bootstrap_ci(s["_rows"], "fabric_ok")
        s["errors"] = error_taxonomy(gold, preds)
        st = stats.get(arm, {})
        s["efficiency"] = {k: st.get(k) for k in ("method", "trainable_params", "total_params", "train_minutes",
                                                   "peak_gpu_gb", "adapter_mb", "hyperparams")}
        report[arm] = s
    # paired significance on the fabric pick, every pair of arms, over the same non-vague queries
    ids = [g["id"] for g in gold if not g["spec"]["needs_followup"]]
    ok = {arm: {r["id"]: bool(r.get("fabric_ok", False)) for r in report[arm]["_rows"]} for arm in report}
    arms = list(report)
    pairs = {}
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            pairs[f"{a} vs {b}"] = mcnemar_exact([ok[a][k] for k in ids], [ok[b][k] for k in ids])
    report["_pairwise_fabric_top1"] = pairs
    return report


def markdown_table(report: dict) -> str:
    arms = [a for a in report if not a.startswith("_")]
    head = "| Metric | " + " | ".join(arms) + " |\n|---|" + "---|" * len(arms) + "\n"
    lines = []
    for m in METRICS:
        lines.append(f"| {m} | " + " | ".join(f"{report[a][m] * 100:.1f}%" for a in arms) + " |")
    lines.append("| fabric_top1 95% CI | " + " | ".join(
        f"{report[a]['fabric_top1_ci95'][0] * 100:.0f}–{report[a]['fabric_top1_ci95'][1] * 100:.0f}%" for a in arms) + " |")
    lines.append("| latency p50 (s) | " + " | ".join(
        f"{report[a]['latency_p50_s']:.2f}" if report[a]["latency_p50_s"] is not None else "–" for a in arms) + " |")
    out = head + "\n".join(lines) + "\n"

    def fmt(v, f):
        return "–" if v is None else f.format(v)

    out += "\n**Efficiency**\n\n| Arm | Trainable params | % of model | Train (min) | Peak GPU (GB) | Adapter (MB) |\n|---|---|---|---|---|---|\n"
    for a in arms:
        e = report[a].get("efficiency", {})
        pct = (100 * e["trainable_params"] / e["total_params"]) if e.get("trainable_params") and e.get("total_params") else None
        out += (f"| {a} | {fmt(e.get('trainable_params'), '{:,}')} | {fmt(pct, '{:.3f}%')} | "
                f"{fmt(e.get('train_minutes'), '{:.1f}')} | {fmt(e.get('peak_gpu_gb'), '{:.1f}')} | "
                f"{fmt(e.get('adapter_mb'), '{:.1f}')} |\n")
    cats = list(next(iter(report[a]["errors"] for a in arms)).keys()) if arms else []
    out += "\n**Error taxonomy** (queries affected, out of n)\n\n| Error | " + " | ".join(arms) + " |\n|---|" + "---|" * len(arms) + "\n"
    for c in cats:
        out += f"| {c} | " + " | ".join(str(report[a]["errors"][c]) for a in arms) + " |\n"
    pw = report.get("_pairwise_fabric_top1", {})
    if pw:
        out += "\n**Fabric pick, paired exact McNemar** (A-only / B-only correct, p)\n\n| Pair | A only | B only | p |\n|---|---|---|---|\n"
        for k, v in pw.items():
            out += f"| {k} | {v['a_only']} | {v['b_only']} | {v['p_value']:.3g}{' *' if v['p_value'] < 0.05 else ''} |\n"
        out += "\n\\* p < 0.05. Unmarked differences may be noise at this test-set size.\n"
    return out


def main(argv=None):
    argv = argv or sys.argv[1:]
    test_path, pred_path = argv[0], argv[1]
    out_dir = Path(argv[2]) if len(argv) > 2 else ROOT / "results" / "llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = evaluate(test_path, pred_path)
    clean = {a: ({k: v for k, v in r.items() if not k.startswith("_")} if not a.startswith("_") else r)
             for a, r in report.items()}
    (out_dir / "eval_report.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
    md = markdown_table(report)
    (out_dir / "eval_table.md").write_text(md, encoding="utf-8")
    _plot(report, out_dir)
    print(md)


def _plot(report, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [a for a in report if not a.startswith("_")]
    show = ("valid_json", "end_use_acc", "wanted_f1", "fibre_acc", "gsm_acc", "followup_f1", "fabric_top1")
    x = np.arange(len(show))
    w = 0.8 / max(1, len(arms))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, a in enumerate(arms):
        ax.bar(x + i * w - 0.4 + w / 2, [report[a][m] * 100 for m in show], w, label=a)
    ax.set_xticks(x, [m.replace("_", "\n") for m in show])
    ax.set(ylabel="%", ylim=(0, 105), title=f"Query → spec, held-out test set (n={report[arms[0]]['n']})")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "eval_chart.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
