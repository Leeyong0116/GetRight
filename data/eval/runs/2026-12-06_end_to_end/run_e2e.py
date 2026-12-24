"""Experiment D runner (plan docs/plans/2026-12-06-experiment-d-end-to-end.md, revision 2). Read-only.

  python data/eval/runs/2026-12-06_end_to_end/run_e2e.py run 1      # stage 1, run 1 (189 items)
  python data/eval/runs/2026-12-06_end_to_end/run_e2e.py run 2
  python data/eval/runs/2026-12-06_end_to_end/run_e2e.py followups  # 3 multi-turn cases x 5
  python data/eval/runs/2026-12-06_end_to_end/run_e2e.py run 3      # stage 2 (R3, R4): the 30 frozen unseen questions

Every item goes through the production Engine.ask (the code behind POST /api/ask), unchanged. Evaluation-only, in memory:
the engine's resolve / retrieve / answer are wrapped per instance to record each stage, and the two DeepSeek chains get a
usage callback (production does not record resolver tokens). DeepSeek guard: every call priced at the PEAK rate; after
each item, stop if actual spend (all Experiment D DeepSeek calls, ledger) + projected spend for the rest of stage 1 is over
USD 1.30 minus an in-flight margin; an HTTP 402 / 401 stops at once. Records are never overwritten.
"""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from scripts.query_understanding_eval import FOLLOW_UP_REGRESSION, GATE_B_REGRESSION, REGRESSION
from src.api.engine import Engine

HERE = Path("/app/data/eval/runs/2026-12-06_end_to_end")
LEDGER = HERE / "deepseek_ledger.json"
HARD_MAX, MARGIN = float("inf"), 0.03  # author 2026-12-06 (run 2): no DeepSeek cap; run 1 ran under USD 1.30. HTTP 402/401 still stops
PEAK = (0.30, 1.20)  # USD per 1M tokens, cache miss (budget audit 2026-12-06): the guard always uses it
OFF_PEAK = (0.15, 0.60)
WORKERS = 4
SETS = [("gold_v2", "data/eval/gold_set_v2.jsonl"), ("rescue_fresh_v1", "data/eval/rescue_fresh_v1.jsonl"), ("noisy_v1", "data/eval/noisy_set_v1.jsonl")]
UNSEEN = ("unseen_v1", "data/eval/unseen_v1.jsonl", "3a7ee6bacd0944db5c52e74a0a9060e6320635e5c6b65f8e9bf6506323e767c7")  # frozen 2026-12-06
FOLLOW_UP_CALLS = sum(1 for _ in FOLLOW_UP_REGRESSION) * 5


def is_peak(t: datetime) -> bool:  # weekdays 01:00-04:00 and 06:00-10:00 UTC (budget audit)
    return t.weekday() < 5 and (1 <= t.hour < 4 or 6 <= t.hour < 10)


class Usage(BaseCallbackHandler):
    """Every DeepSeek call: tokens and cost (peak price for the guard, time-of-call price for the report)."""

    def __init__(self):
        self.lock, self.calls, self.local = threading.Lock(), [], threading.local()

    def on_llm_end(self, response, **kwargs):
        for gens in response.generations:
            for g in gens:
                u = getattr(g.message, "usage_metadata", None) or {}
                meta = getattr(g.message, "response_metadata", None) or {}
                tu = meta.get("token_usage") or {}
                inp, out = u.get("input_tokens", 0), u.get("output_tokens", 0)
                now = datetime.now(timezone.utc)
                rate = PEAK if is_peak(now) else OFF_PEAK
                call = {"utc": now.isoformat(timespec="seconds"), "input": inp, "output": out,
                        "cache_hit": tu.get("prompt_cache_hit_tokens"), "reasoning": (u.get("output_token_details") or {}).get("reasoning"),
                        "usd_peak": (inp * PEAK[0] + out * PEAK[1]) / 1e6, "usd_time_rate": (inp * rate[0] + out * rate[1]) / 1e6}
                with self.lock:
                    self.calls.append(call)
                items = getattr(self.local, "calls", None)
                if items is not None:
                    items.append(call)

    def total(self):
        with self.lock:
            return sum(c["usd_peak"] for c in self.calls), sum(c["usd_time_rate"] for c in self.calls), len(self.calls)


def ledger():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else {"hard_max_usd": HARD_MAX, "parts": {}}


def spent_before(part):
    return sum(p["usd_peak"] for k, p in ledger()["parts"].items() if k != part)


def save_ledger(part, usage, extra=None):
    led = ledger()
    peak, rate, n = usage.total()
    led["parts"][part] = {"usd_peak": round(peak, 5), "usd_time_rate": round(rate, 5), "calls": n,
                          "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **(extra or {})}
    led["total_usd_peak"] = round(sum(p["usd_peak"] for p in led["parts"].values()), 5)
    LEDGER.write_text(json.dumps(led, indent=1))


def build_engine(usage):
    engine = Engine.from_config("/app/config/config.yaml")
    assert engine.config["api"]["query_understanding"] is True
    answerer = engine._get_answerer()
    answerer.chain = answerer.chain.with_config(callbacks=[usage])
    answerer.resolve_chain = answerer.resolve_chain.with_config(callbacks=[usage])
    stage = threading.local()
    orig = {k: getattr(engine, k) for k in ("resolve", "retrieve", "answer")}

    def wrap(name):
        def inner(*a, **kw):
            t = time.perf_counter()
            out = orig[name](*a, **kw)
            if hasattr(stage, "ms"):  # set per item by ask(); the follow-up checks call resolve without it
                stage.ms[name] = round((time.perf_counter() - t) * 1000)
                stage.out[name] = out
            return out
        return inner

    for k in orig:
        setattr(engine, k, wrap(k))
    return engine, stage


def items_stage2():
    import hashlib
    name, path, sha = UNSEEN
    assert hashlib.sha256(Path(f"/app/{path}").read_bytes()).hexdigest() == sha, "unseen_v1.jsonl is not the frozen file"
    rows = [{"set": name, "id": g["id"], "question": g["question"], "region": g.get("region"), "scope": g["scope_class"],
             "borderline": g["borderline"], "expected": g.get("expected_chunk_ids") or [], "reference_answer": g.get("reference_answer")}
            for g in map(json.loads, open(f"/app/{path}", encoding="utf-8"))]
    assert len(rows) == 30, len(rows)
    return rows


def items():
    rows = []
    for name, path in SETS:
        for g in map(json.loads, open(f"/app/{path}", encoding="utf-8")):
            rows.append({"set": name, "id": g["id"], "question": g["question"], "region": g.get("region"), "scope": g["scope_class"],
                         "expected": g.get("expected_chunk_ids") or [], "reference_answer": g.get("reference_answer")})
    for n, (q, region, required, prefix) in enumerate(REGRESSION + GATE_B_REGRESSION, 1):
        rows.append({"set": "regression", "id": f"REG-{n:02d}", "question": q, "region": region, "scope": None, "expected": [],
                     "required": required, "prefix": prefix, "reference_answer": None})
    assert len(rows) == 189, len(rows)
    return rows


def ask(engine, stage, usage, item):
    stage.ms, stage.out = {}, {}
    usage.local.calls = []
    t = time.perf_counter()
    rec = {**item, "error": None}
    try:
        a = engine.ask(item["question"], item["region"])
        rec["answer"] = a.model_dump()
    except Exception as e:  # recorded, never replaced
        rec["answer"], rec["error"] = None, f"{type(e).__name__}: {e}"[:400]
    res, ret = stage.out.get("resolve"), stage.out.get("retrieve")
    rec["resolution"] = {"decision": res.decision, "query": res.query, "options": list(res.options or [])} if res else None
    if ret is not None:
        retrieved = [c.chunk_id for c in ret.chunks if c.added_because == "retrieved"]
        rec["retrieval"] = {"searched": ret.query, "gate_score": ret.gate_score, "threshold": ret.threshold, "abstained": ret.abstained,
                            "abstain_reason": ret.abstain_reason, "detected_language": ret.detected_language, "top5": retrieved[:5],
                            "chunks": [[c.chunk_id, c.added_because] for c in ret.chunks]}
    else:
        rec["retrieval"] = None
    rec["stage_ms"] = {**stage.ms, "total": round((time.perf_counter() - t) * 1000)}
    calls = usage.local.calls
    rec["deepseek_calls"] = calls
    rec["usd_peak"] = sum(c["usd_peak"] for c in calls)
    return rec


def run(label):
    out = HERE / f"records_run{label}.jsonl"
    assert not out.exists(), "records are never overwritten"
    usage = Usage()
    engine, stage = build_engine(usage)
    stage2 = label in ("3", "4")  # plan Section 3: R3 and R4 are the two stage 2 runs
    todo = items_stage2() if stage2 else items()
    part = f"stage{2 if stage2 else 1}_run{label}"
    before = spent_before(part)
    # Projection: the rest of this run plus the follow-up resolver calls.
    later_items = 0  # author 2026-12-06: run 1 + follow-ups only; run 2 needs its own approval, so it is not projected here
    stopped, done, results = None, 0, {}
    pool = ThreadPoolExecutor(WORKERS)
    futures = {pool.submit(ask, engine, stage, usage, it): n for n, it in enumerate(todo)}
    with open(out, "w", encoding="utf-8") as f:
        for fut in as_completed(futures):
            n = futures[fut]
            rec = fut.result()
            rec["order"] = n
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done += 1
            peak, _, _ = usage.total()
            mean = peak / done
            projected = mean * (len(todo) - done + later_items) + (0 if stage2 else 0.0004 * FOLLOW_UP_CALLS)
            a = rec["answer"]
            print(f"{done:3d} {rec['set'][:6]} {rec['id']:14} {(a or {}).get('status', 'ERROR'):20} usd {before + peak:.4f} (+proj {projected:.3f})", flush=True)
            if rec["error"] and any(s in rec["error"] for s in ("HTTP 402", "HTTP 401", "Insufficient Balance")):
                stopped = f"provider refused: {rec['error'][:200]}"
            elif before + peak + projected > HARD_MAX - MARGIN:
                stopped = f"DeepSeek guard: spent {before + peak:.4f} + projected {projected:.4f} > {HARD_MAX} - {MARGIN}"
            if stopped:
                pool.shutdown(wait=True, cancel_futures=True)
                break
    pool.shutdown(wait=True)
    save_ledger(part, usage, {"items_done": done, "items_planned": len(todo), "stopped": stopped})
    peak, rate, n = usage.total()
    print(("STOPPED: " + stopped) if stopped else "COMPLETE", f"run {label}: {done}/{len(todo)} items, {n} DeepSeek calls, "
          f"USD {peak:.4f} at peak price ({rate:.4f} at time-of-call price); Experiment D total {ledger()['total_usd_peak']:.4f}")


def followups():
    out = HERE / "followups.json"
    assert not out.exists()
    usage = Usage()
    engine, _ = build_engine(usage)
    if spent_before("stage1_followups") + 0.0004 * FOLLOW_UP_CALLS > HARD_MAX - MARGIN:
        sys.exit("DeepSeek guard: no room for the follow-up checks")
    rows = []
    for turns, question, must, never in FOLLOW_UP_REGRESSION:  # as scripts/query_understanding_eval.follow_up_regression
        with ThreadPoolExecutor(5) as pool:
            res = list(pool.map(lambda _: engine.resolve(question, turns), range(5)))
        for r in res:
            ok = r.decision == "rewrite" and must in r.query.lower() and never not in r.query.lower()
            rows.append({"question": question, "must": must, "never": never, "ok": ok, "decision": r.decision, "query": r.query, "options": list(r.options or [])})
    out.write_text(json.dumps({"passed": f"{sum(r['ok'] for r in rows)}/{len(rows)}", "rows": rows}, indent=1, ensure_ascii=False))
    save_ledger("stage1_followups", usage)
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} follow-up resolutions pass; Experiment D total USD {ledger()['total_usd_peak']:.4f}")


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "followups": followups}[sys.argv[1]]()
