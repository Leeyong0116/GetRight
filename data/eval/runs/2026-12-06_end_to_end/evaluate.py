"""Experiment D, E1: offline evaluation of a run (plan Section 5, measures A, B, C; material-defect scan; watch cases).
No API call. Reads records_run<N>.jsonl; writes eval_run<N>.json and watch_run<N>.md.
Run: docker compose run --rm -T -e PYTHONPATH=/app ml python data/eval/runs/2026-12-06_end_to_end/evaluate.py 1
"""
import json
import re
import sys
from pathlib import Path
from statistics import median

from scripts.answer_run_summary import _leaks
from scripts.prompt_experiment import _cites_expected, uncited_kinds
from src.evaluation.retrieval_eval import hit_at_k, recall, reciprocal_rank
from src.generation.citations import MARKER
from src.generation.condense import added_numbers

HERE = Path("/app/data/eval/runs/2026-12-06_end_to_end")
RUN = sys.argv[1]
WATCH = ["SWK-106", "JTKSM-68", "JPPM-013", "SBH-078"]
recs = [json.loads(l) for l in open(HERE / f"records_run{RUN}.jsonl", encoding="utf-8")]
recs.sort(key=lambda r: r["order"])
texts = {c["chunk_id"]: c["content"] for c in map(json.loads, open("/app/data/processed/chunks.jsonl", encoding="utf-8"))}
awards = [json.loads(l) for l in open("/app/data/processed/award_chunks.jsonl", encoding="utf-8")]
texts |= {a["chunk_id"]: a["content"] for a in awards}
ea_awards = {a["doc_id"] for a in awards if "Employment Act 1955" in a["statutes_applied"]}
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def outcome(r):
    a = r["answer"]
    if a is None:
        return "error"
    return a["abstention"]["reason"] if a.get("abstention") else a["status"]


def numbers_not_in_context(r):
    a, ret = r["answer"], r["retrieval"] or {}
    seen = " ".join([r["question"], ret.get("searched") or ""] + [texts.get(i, "") for i, _ in ret.get("chunks", [])])
    text = MARKER.sub(" ", a["answer"] + "\n" + "\n".join(a.get("limits") or []))
    return added_numbers(THOUSANDS.sub("", seen), THOUSANDS.sub("", text))  # "RM10,000" is one number, not 10 and 000


def abstention(rows):
    ins = [r for r in rows if r["scope"] == "in_scope"]
    outs = [r for r in rows if r["scope"] in ("out_of_scope", "external")]
    where = lambda rs: {o: sum(outcome(r) == o for r in rs) for o in sorted({outcome(r) for r in rs})}
    return {"in_scope": len(ins), "in_scope_answered": sum(outcome(r) == "answered" for r in ins),
            "in_scope_not_answered_by_where": {k: v for k, v in where(ins).items() if k != "answered"},
            "out_of_scope": len(outs), "out_of_scope_answered": [r["id"] for r in outs if outcome(r) == "answered"],
            "out_of_scope_declined_by_where": {k: v for k, v in where(outs).items() if k != "answered"},
            "clarify": sum(outcome(r) == "clarify" for r in rows)}


def retrieval(rows):
    rs = [r for r in rows if r["expected"] and r["scope"] == "in_scope"]  # in scope only, as in earlier reports
    top = lambda r: (r["retrieval"] or {}).get("top5") or []
    ctx = lambda r: [i for i, _ in (r["retrieval"] or {}).get("chunks", [])]
    prec = [len(set(ctx(r)) & set(r["expected"])) / len(ctx(r)) for r in rs if ctx(r)]
    return {"items": len(rs), "no_retrieval": [r["id"] for r in rs if not r["retrieval"]],
            "hit@5": round(sum(hit_at_k(top(r), r["expected"], 5) for r in rs) / len(rs), 3),
            "mrr@5": round(sum(reciprocal_rank(top(r), r["expected"]) for r in rs) / len(rs), 3),
            "recall@5": round(sum(recall(top(r), r["expected"]) for r in rs) / len(rs), 3),
            "id_context_recall": round(sum(recall(ctx(r), r["expected"]) for r in rs) / len(rs), 3),
            "id_context_precision": round(sum(prec) / len(prec), 3) if prec else None}


def generation(rows):
    ans = [r for r in rows if outcome(r) == "answered"]
    exp = [r for r in ans if r["expected"]]
    stage = lambda k: [r["stage_ms"][k] for r in rows if k in r["stage_ms"]]
    calls = [c for r in ans for c in r["deepseek_calls"]]
    return {"answered": len(ans),
            "expected_cited (answered items with expected ids)": f"{sum(_cites_expected(r['answer']['citations'], r['expected']) for r in exp)}/{len(exp)}",
            "invalid_markers": [r["id"] for r in ans if r["answer"]["checks"].get("invalid_markers")],
            "region_leaks": [r["id"] for r in ans if _leaks(r["region"], r["answer"]["citations"], ea_awards)],
            "section_names_in_prose": [r["id"] for r in ans if r["answer"]["checks"].get("provision_mentions")],
            "truncated": [r["id"] for r in ans if r["answer"]["checks"].get("truncated")],
            "uncited_per_answer": round(sum(r["answer"]["checks"]["uncited_sentences"] for r in ans) / max(len(ans), 1), 2),
            "uncited_by_kind": {k: sum(len(v) if isinstance(v, list) else v for v in (uncited_kinds(r["answer"]["answer"])[k] for r in ans))
                                for k in ("headings", "limitation_statements", "table_cells", "other")},
            "uncited_other": {r["id"]: o for r in ans if (o := uncited_kinds(r["answer"]["answer"])["other"])},
            "numbers_not_in_context": {r["id"]: n for r in ans if (n := numbers_not_in_context(r))},
            "latency_ms (4 parallel workers; the first items include model loading)": {k: {"median": median(v), "p95": pct(v, 0.95)} for k in ("resolve", "retrieve", "answer", "total") if (v := stage(k))},
            "words_median": median(len(r["answer"]["answer"].split()) for r in ans) if ans else None,
            "tokens_per_answered_item_median": {k: median(sum(c[k] or 0 for c in r["deepseek_calls"]) for r in ans) for k in ("input", "output", "reasoning")} if ans else {},
            "usd_peak_per_answered_item_median": round(median(r["usd_peak"] for r in ans), 5) if ans else None,
            "deepseek_calls": len(calls)}


def regression(rows):
    out = []
    for r in rows:
        o, cited = outcome(r), [c["chunk_id"] for c in (r["answer"] or {}).get("citations", [])]
        ok = {"answered": o == "answered" and (r["prefix"] is None or any(c.startswith(r["prefix"]) for c in cited)),
              "not answered": o not in ("answered", "error")}.get(r["required"], o == r["required"])
        out.append({"id": r["id"], "question": r["question"][:90], "required": r["required"], "outcome": o, "ok": ok, "cited": cited})
    return {"passed": f"{sum(x['ok'] for x in out)}/{len(out)}", "failed": [x for x in out if not x["ok"]]}


def main():
    sets = list(dict.fromkeys(r["set"] for r in recs))
    report = {"run": RUN, "records": len(recs), "errors": {r["id"]: r["error"] for r in recs if r["error"]},
              "usd_peak_total": round(sum(r["usd_peak"] for r in recs), 4)}
    for s in sets:
        rows = [r for r in recs if r["set"] == s]
        report[s] = regression(rows) if s == "regression" else {"A_abstention": abstention(rows), "B_retrieval": retrieval(rows), "C_generation": generation(rows)}
        if any(r.get("borderline") for r in rows):  # author's decision A (unseen set): decline rates with and without the borderline items
            report[s]["A_abstention_without_borderline"] = abstention([r for r in rows if not r.get("borderline")])
    # Material-defect scan (code part; Section 6). Dropped provisos and citation-vs-source are read by hand.
    nonreg = [r for r in recs if r["set"] != "regression"]
    report["material_defect_candidates"] = {
        "region_leaks": [r["id"] for r in nonreg if outcome(r) == "answered" and _leaks(r["region"], r["answer"]["citations"], ea_awards)],
        "invalid_markers": [r["id"] for r in nonreg if outcome(r) == "answered" and r["answer"]["checks"].get("invalid_markers")],
        "out_of_scope_answered": [r["id"] for r in nonreg if r["scope"] != "in_scope" and outcome(r) == "answered"],
        "numbers_not_in_context (read each)": {r["id"]: n for r in nonreg if outcome(r) == "answered" and (n := numbers_not_in_context(r))},
        "citation_not_in_context": [r["id"] for r in nonreg if outcome(r) == "answered"
                                    and {c["chunk_id"] for c in r["answer"]["citations"]} - {i for i, _ in (r["retrieval"] or {}).get("chunks", [])}],
    }
    (HERE / f"eval_run{RUN}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    md = [f"# Watch cases, run {RUN}\n"]
    for w in WATCH:
        for r in (x for x in recs if x["id"] == w):
            a = r["answer"] or {}
            md.append(f"\n## {w} ({r['set']}, {r['scope']}, region {r['region']})\n\n**Question:** {r['question']}\n\n"
                      f"**Outcome:** {outcome(r)}; understood as: {(r['resolution'] or {}).get('query')}; gate score {(r['retrieval'] or {}).get('gate_score')}\n\n"
                      f"**Expected:** {r['expected']}; **top5:** {(r['retrieval'] or {}).get('top5')}\n\n**Reference:** {r['reference_answer']}\n\n"
                      f"**Answer:**\n\n{a.get('answer') or ''}\n\n**Citations:** " + "; ".join(f"[{c['number']}] {c['citation']}" for c in a.get("citations", [])) + "\n")
    (HERE / f"watch_run{RUN}.md").write_text("".join(md), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False)[:12000])


main()
