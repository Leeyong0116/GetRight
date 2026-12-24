# Run: docker compose run --rm ml python -m scripts.query_understanding_eval dev|regression|follow_up_regression|retrieval|answers|followups|coarse_gate
"""Query understanding evaluation (plan docs/plans/2026-12-01-query-understanding.md, Section 7).

regression the mandatory everyday-language cases (plan 2026-12-01-recovery-suggestions.md, Section 4): the
           whole pipeline (understanding, retrieval, generation); each must reach its required outcome
coarse_gate approach B (2026-12-01): the gate threshold from the out-of-scope side by the rule fixed on
           2026-10-21 (lowest threshold declining >= 70% of out-of-scope questions; src/evaluation/gate_rules.py),
           calibrated on gold v2 and checked on noisy v1; answers for every question B newly lets through
dev        the 8 everyday probe questions of 2026-12-01: the only place the resolver wording is
           checked (not in the noisy set; never tuned on the test sets)
retrieval  gold v2 and noisy v1, understanding off vs on, the frozen retrieval and gate 0.0325:
           hit@5 / MRR / recall (src/evaluation/retrieval_eval.py), declines at the fixed threshold,
           KEEP counts, stability (understood twice), added latency
answers    generation (config: DeepSeek, thinking on, m4-v6) for every item whose searched text
           changed, off vs on: the grounding checks of scripts/answer_run_summary.py
followups  the independence test (gold v2 after an unrelated turn, seed 42) and the 12 conversations,
           against the resolver thinking-off results of 2026-12-01 (2026-12-01_resolver_thinking.json)

Outputs: data/eval/runs/2026-12-01_qu_<step>.json(l)
"""
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from src.api.engine import Engine
from src.evaluation.retrieval_eval import retrieval_metrics
from src.generation.condense import Turn

RUNS = Path("data/eval/runs")
SETS = {"gold_v2": Path("data/eval/gold_set_v2.jsonl"), "noisy_v1": Path("data/eval/noisy_set_v1.jsonl")}
MODE, THRESHOLD = "hybrid_rerank", 0.0325
DEV = [  # 2026-12-01 probes (everyday wording); development only
    "my boss never pay my salary for 2 month", "can my emplyer cut my salery", "how many day annual leve i get",
    "kena fired without notis, can or not", "boss suruh kerja OT tapi tak bayar", "my maid also need minimum wage?",
    "pregnant can kena sack?", "mc how many days"]


# (question, region, required outcome, a chunk id prefix an answer must cite)
REGRESSION = [
    ("can my emplyer cut my salery", "peninsular", "clarify", None),
    ("my boss never pay my salary for 2 month", "peninsular", "answered", None),
    ("how many day annual leve i get", "peninsular", "answered", "EA1955_s60E"),
    ("kena fired without notis, can or not", "peninsular", "answered", None),
    ("my maid also need minimum wage?", "peninsular", "answered", "MWO2024"),
    ("pregnant can kena sack?", "peninsular", "answered", "EA1955_s41A"),
    ("mc how many days", "peninsular", "answered", "EA1955_s60F"),
    ("how many days MC n hospital leave i get now after the 1 jan 2023 changes", "peninsular", "answered", "EA1955_s60F"),
    ("boss suruh kerja OT tapi tak bayar", "peninsular", "language", None),
    ("wat is judicial review", None, "not answered", None),
    ("private employment agency licence fee how much", "sabah", "not answered", None),
]
# Run by regression() only, kept out of REGRESSION (the recorded prompt-experiment item set).
# GH-IS-09 (2026-12-05): at gate 0.01 answered wrongly without EA s.20 (final wages by the last day); known failing.
GATE_B_REGRESSION = [
    ("I've handed in my resignation and I'm working out my one month. Will my last pay come on the usual payday or on my last day?",
     "peninsular", "answered", "EA1955_s20"),
]

# Multi-turn cases (2026-12-02): a meaning settled by a picked clarification must carry over, unless the user
# changes it. History as the browser sends it: the clarify turn carries its message and options.
ASK = "Your question could mean more than one thing. Which do you mean? "
DEDUCT, REDUCE = "Can my employer make a deduction from my wages?", "Can my employer reduce my wage rate?"
WITHHOLD = "Can my employer withhold wages I have already earned?"
SUSPEND = "Can my employer suspend me without pay?"
DEDUCT_ANSWER = ("Your employer can deduct from your wages only if the deduction is permitted by the law [1][2]. "
                 "The total deductions in any one month cannot exceed 50% of the wages you earned in that month [3].")
WITHHOLD_ANSWER = "Your employer must pay your wages no later than the seventh day after the wage period [1]."
# (history turns, follow-up, a word the rewrite must contain, a word it must not contain)
FOLLOW_UP_REGRESSION = [
    ([Turn("can my emplyer cut my salery", ASK + f"{DEDUCT} | {REDUCE}"), Turn(DEDUCT, DEDUCT_ANSWER)],
     "what the range of salary he can cut", "deduct", "reduc"),
    ([Turn("can my boss stop my pay", ASK + f"{WITHHOLD} | {SUSPEND}"), Turn(WITHHOLD, WITHHOLD_ANSWER)],
     "how long he can stop it", "wages", "suspen"),
    ([Turn("can my emplyer cut my salery", ASK + f"{DEDUCT} | {REDUCE}"), Turn(DEDUCT, DEDUCT_ANSWER)],
     "ok and what about lowering my pay rate from next month, can he cut it?", "reduc", "deduct"),
]


def regression():
    engine = _engine(True)

    def run(case):
        question, region, required, prefix = case
        start = time.perf_counter()
        a = engine.ask(question, region)
        outcome = a.abstention.reason if a.abstention else a.status
        cited = [c.chunk_id for c in a.citations]
        ok = {"answered": a.status == "answered" and (prefix is None or any(c.startswith(prefix) for c in cited)),
              "not answered": a.status != "answered"}.get(required, outcome == required)
        return {"question": question, "region": region, "required": required, "ok": ok, "outcome": outcome,
                "interpreted_as": a.interpreted_as, "options": a.follow_up_questions if outcome == "clarify" else [],
                "cited": cited, "ms": round((time.perf_counter() - start) * 1000)}

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(run, REGRESSION + GATE_B_REGRESSION))
    for r in rows:
        print(f"{'PASS' if r['ok'] else 'FAIL'} {r['outcome']:20} {r['ms']:6}ms | {r['question']}\n"
              f"      interpreted_as: {r['interpreted_as']} | options: {r['options']} | cited: {r['cited'][:3]}")
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} regression cases pass")
    (RUNS / "2026-12-02_qu_regression.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return rows


def follow_up_regression(repeats=5):
    """Each multi-turn case resolved `repeats` times (the resolver varies between calls): all must pass."""
    engine, rows = _engine(True), []
    for turns, question, must, never in FOLLOW_UP_REGRESSION:
        with ThreadPoolExecutor(repeats) as pool:
            out = list(pool.map(lambda _: engine.resolve(question, turns), range(repeats)))
        for r in out:
            ok = r.decision == "rewrite" and must in r.query.lower() and never not in r.query.lower()
            rows.append({"question": question, "ok": ok, "decision": r.decision, "query": r.query, "options": r.options})
            print(f"{'PASS' if ok else 'FAIL'} {r.decision:8} | {question}\n      -> {r.query} {r.options or ''}")
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} follow-up resolutions pass")
    (RUNS / "2026-12-02_qu_follow_up_regression.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return rows


def _load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def _p95(values):
    values = sorted(values)
    return values[round(0.95 * (len(values) - 1))] if values else None


def _engine(understanding: bool) -> Engine:
    engine = Engine.from_config()
    engine.config["api"]["query_understanding"] = understanding
    return engine


def _understand(engine, question):
    start = time.perf_counter()
    res = engine.resolve(question, [])
    return res, round((time.perf_counter() - start) * 1000)


def dev():
    engine = _engine(True)
    for q in DEV:
        res, ms = _understand(engine, q)
        r = engine.retriever.retrieve(res.query, "peninsular", MODE, gate=False)
        print(f"{res.decision:7} {ms:5}ms gate {r.gate_score if r.gate_score is not None else '-':>8} | {q}\n        -> {res.query}")


def _record(retriever, item, query):
    r = retriever.retrieve(query, item["region"], MODE, gate=False)
    return {"id": item["id"], "query": query, "gate_score": r.gate_score, "abstain_reason": r.abstain_reason,
            "ranked": [c.chunk_id for c in r.chunks if c.added_because == "retrieved"],
            "final": [c.chunk_id for c in r.chunks if c.added_because != "award"]}


def _declines(records, gold):
    def declined(r):
        return r["gate_score"] is None or r["gate_score"] < THRESHOLD
    ins = [r for r in records if gold[r["id"]]["scope_class"] == "in_scope"]
    out = [r for r in records if gold[r["id"]]["scope_class"] == "out_of_scope"]
    return {"in_scope_wrongly_declined": f"{sum(map(declined, ins))}/{len(ins)}",
            "in_scope_wrongly_declined_ids": [r["id"] for r in ins if declined(r)],
            "out_of_scope_accepted": f"{sum(not declined(r) for r in out)}/{len(out)}",
            "out_of_scope_accepted_ids": [r["id"] for r in out if not declined(r)]}


def retrieval():
    engine = _engine(True)
    report, rows = {}, []
    for name, path in SETS.items():
        items = _load(path)
        gold = {g["id"]: g for g in items}
        off, on = [], []
        for item in items:
            first, ms = _understand(engine, item["question"])
            second, _ = _understand(engine, item["question"])
            off.append(_record(engine.retriever, item, item["question"]))
            on.append(_record(engine.retriever, item, first.query))
            rows.append({"set": name, "id": item["id"], "question": item["question"], "decision": first.decision,
                         "understood": first.query, "ms": ms, "repeat_decision": second.decision,
                         "repeat_understood": second.query, "off": off[-1], "on": on[-1]})
            print(name, item["id"], first.decision, ms, "|", first.query[:100], flush=True)
        mine = [r for r in rows if r["set"] == name]
        report[name] = {
            "items": len(items),
            "keep": f"{sum(r['decision'] == 'keep' for r in mine)}/{len(mine)}",
            "clarify_ids": [r["id"] for r in mine if r["decision"] == "clarify"],
            "stable_decision": f"{sum(r['decision'] == r['repeat_decision'] for r in mine)}/{len(mine)}",
            "stable_text": f"{sum(r['understood'] == r['repeat_understood'] for r in mine)}/{len(mine)}",
            "added_ms": {"median": median(r["ms"] for r in mine), "p95": _p95([r["ms"] for r in mine])},
            "off": {"retrieval": retrieval_metrics(off, gold)["overall"], **_declines(off, gold),
                    "misses_at_5": retrieval_metrics(off, gold)["misses_at_5"]},
            "on": {"retrieval": retrieval_metrics(on, gold)["overall"], **_declines(on, gold),
                   "misses_at_5": retrieval_metrics(on, gold)["misses_at_5"]},
        }
    # Final check before the freeze (2026-12-02, resolver with CLARIFY and the terminology fix); the adopted
    # 2026-12-01_qu_retrieval* files stay as they are.
    with open(RUNS / "2026-12-02_qu_retrieval.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    json.dump(report, open(RUNS / "2026-12-02_qu_retrieval_report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))


def answers():
    """Items whose searched text changed: answers with the user's text (off) and the understood one (on)."""
    from src.generation.answer import abstained_answer
    engine = _engine(True)
    rows = [r for r in _load(RUNS / "2026-12-01_qu_retrieval.jsonl") if r["understood"] != r["question"]]
    items = {(s, g["id"]): g for s, p in SETS.items() for g in _load(p)}

    def run(row):
        item = items[(row["set"], row["id"])]
        out = {"set": row["set"], "id": row["id"]}
        for mode, query in (("off", row["question"]), ("on", row["understood"])):
            result = engine.retriever.retrieve(query, item["region"], MODE, gate=True)
            answer = abstained_answer(result) if result.abstained else engine.answer(result, row["question"])
            out[mode] = answer.model_dump()
        return out

    with ThreadPoolExecutor(4) as pool, open(RUNS / "2026-12-01_qu_answers.jsonl", "w", encoding="utf-8") as f:
        for out in pool.map(run, rows):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            print(out["set"], out["id"], out["off"]["status"], "->", out["on"]["status"], flush=True)


def followups():
    engine = _engine(True)
    gold = _load(SETS["gold_v2"])
    baseline = {r["id"]: r["answer"] for r in _load(RUNS / "2026-11-30_answers_deepseek_m4-v4_gold-v2.jsonl")}
    before = json.load(open(RUNS / "2026-12-01_resolver_thinking.json"))
    rng = random.Random(42)  # the donor choice of scripts/follow_up_checks.py (B)
    donors = [g for g in gold if baseline[g["id"]]["status"] == "answered"]
    independence = []
    for it in gold:
        donor = rng.choice([d for d in donors if d["topic"] != it["topic"] and d["id"] != it["id"]])
        a = baseline[donor["id"]]
        turns = [Turn(donor["question"], (a["answer"] or "")[:1000] or None,
                      [f"[{c['number']}] {c['citation']}" for c in a["citations"][:10]])]
        alone = engine.resolve(it["question"], [])
        res = engine.resolve(it["question"], turns)
        independence.append({"id": it["id"], "donor": donor["id"], "question": it["question"], "decision": res.decision,
                             "query": res.query, "alone_decision": alone.decision, "alone_query": alone.query})
    conversations = []
    for c in before["conversations"]:
        if "note" in c:
            continue
        a1 = engine.ask(c["q1"], c["region"])
        turns = [Turn(a1.interpreted_as or c["q1"], (a1.answer or "")[:1000] or None,
                      [f"[{x.number}] {x.citation}" for x in a1.citations[:10]])]
        res = engine.resolve(c["q2"], turns)
        conversations.append({"q1": c["q1"], "q2": c["q2"], "before": c["off"], "decision": res.decision, "query": res.query})
    report = {
        "independence_keep_or_same_as_alone": f"{sum(r['decision'] == 'keep' or r['query'] == r['alone_query'] for r in independence)}/{len(independence)}",
        "independence_unclear": [r["id"] for r in independence if r["decision"] == "unclear"],
        "conversations_same_decision_as_before": f"{sum(c['decision'] == c['before']['decision'] for c in conversations)}/{len(conversations)}",
        "independence": independence, "conversations": conversations}
    json.dump(report, open(RUNS / "2026-12-02_qu_followups.json", "w"), indent=2, ensure_ascii=False)
    print({k: v for k, v in report.items() if k not in ("independence", "conversations")})
    for r in independence:
        if r["decision"] != "keep" and r["query"] != r["alone_query"]:
            print(f"  {r['id']} after {r['donor']}: {r['decision']} | {r['question'][:80]}\n     with turn: {r['query'][:120]}\n     alone:     {r['alone_query'][:120]}")
    for c in conversations:
        print(f"  {c['q2']:45} before {c['before']['decision']:7} {c['before']['query'][:60]} | now {c['decision']:7} {c['query'][:70]}")


def coarse_gate():
    from src.evaluation.gate_rules import MIN_OOS_DECLINED, select_oos_threshold
    engine = _engine(True)
    rows = []
    for name, path in SETS.items():
        for item in _load(path):
            res = engine.resolve(item["question"], [])
            row = {"set": name, "id": item["id"], "scope": item["scope_class"], "question": item["question"],
                   "decision": res.decision, "understood": res.query, "options": list(res.options), "score": None}
            if res.decision != "clarify":  # nothing is searched for a clarification
                row["score"] = engine.retriever.retrieve(res.query, item["region"], MODE, gate=False).gate_score
            rows.append(row)
    def score(r):
        return -1.0 if r["score"] is None else r["score"]
    t = select_oos_threshold([score(r) for r in rows if r["set"] == "gold_v2" and r["scope"] == "out_of_scope"],
                             MIN_OOS_DECLINED)
    band = [r for r in rows if r["decision"] != "clarify" and t <= score(r) < THRESHOLD]
    items = {(s, g["id"]): g for s, p in SETS.items() for g in _load(p)}

    def run(r):
        g = items[(r["set"], r["id"])]
        result = engine.retriever.retrieve(r["understood"], g["region"], MODE, gate=False)
        a = engine.answer(result, r["question"]).model_dump()
        return {**r, "status": a["status"], "answer": a["answer"], "cited": [c["chunk_id"] for c in a["citations"]],
                "expected": g["expected_chunk_ids"], "reference": g["reference_answer"], "checks": a["checks"],
                "region": g["region"], "citations": a["citations"]}

    with ThreadPoolExecutor(4) as pool:
        answered = list(pool.map(run, band))
    report = {"rule": f"lowest threshold declining >= {MIN_OOS_DECLINED:.0%} of gold v2 out-of-scope (2026-10-21)",
              "threshold_B": t, "threshold_A": THRESHOLD}
    for name in SETS:
        mine = [r for r in rows if r["set"] == name]
        for scope in ("in_scope", "out_of_scope"):
            group = [r for r in mine if r["scope"] == scope]
            report[f"{name}_{scope}"] = {
                "n": len(group), "clarify": sum(r["decision"] == "clarify" for r in group),
                "declined_A": sum(r["decision"] != "clarify" and score(r) < THRESHOLD for r in group),
                "declined_B": sum(r["decision"] != "clarify" and score(r) < t for r in group),
                "band_ids": [r["id"] for r in group if r in band]}
    json.dump({"report": report, "rows": rows, "band_answers": answered},
              open(RUNS / "2026-12-01_coarse_gate.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2))
    for a in answered:
        print(f"\n===== [{a['set']} {a['scope']}] {a['id']} score {a['score']:.4f} -> {a['status']}\n  Q: {a['question']}\n"
              f"  searched: {a['understood']}\n  expected: {a['expected']} | cited: {a['cited']}\n  reference: {(a['reference'] or '')[:300]}\n"
              f"  ANSWER: {(a['answer'] or '')[:1200]}")
    for r in rows:
        if r["decision"] == "clarify":
            print(f"\nCLARIFY [{r['set']} {r['scope']}] {r['id']}: {r['question'][:100]} -> {r['options']}")


if __name__ == "__main__":
    {"dev": dev, "regression": regression, "follow_up_regression": follow_up_regression, "retrieval": retrieval, "answers": answers, "followups": followups,
     "coarse_gate": coarse_gate}[sys.argv[1]]()
