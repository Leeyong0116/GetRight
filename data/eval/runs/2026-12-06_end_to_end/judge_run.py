"""Experiment D, J1: RAGAS with GPT-6.2 Sol as judge on R1's answered in-scope gold v2 items (plan Section 5 D).
Author's decisions 2026-12-06 (after the J0 diagnosis, devlog "J0 faithfulness diagnosis"):
- contexts are the numbered blocks exactly as the generator saw them (production src.generation.prompt._block over the
  stored chunks): the judge needs the citation and jurisdiction headers, bare chunk text made it fail every territory claim;
- context precision on the top 5 retrieved blocks only (cost); faithfulness and context recall on every block shown;
- "GetRight did not find ..." sentences stay in the faithfulness score (reported as a limitation, never removed);
- the same compatibility rewrite as the J0 retry (max_completion_tokens, no temperature / top_p, reasoning_effort low).
The 3 J0 items are judged again here (the J0 retry used bare contexts and is not valid). Items in file order (R1 order).
Guard: OpenAI cumulative spend on 2026-12-06 never above USD 3.50. Resumable: finished items are skipped.
Outputs: ragas_scores.jsonl (one line per item), judge_raw.jsonl (every request and reply).
Run: docker compose run --rm -T -e PYTHONPATH=/app ml python data/eval/runs/2026-12-06_end_to_end/judge_run.py
J2 (author 2026-12-06, stage 2): `judge_run.py j2` judges the 12 answered in-scope R3 items of the frozen unseen set, same
metrics and contexts; R4 is not judged. Cap raised by the author to USD 3.75 cumulative; besides the per-request guard, it
stops before an item if spend + projected spend (mean cost per finished item, J1's mean before the first) would pass the cap.
Outputs: ragas_scores_j2.jsonl, judge_raw_j2.jsonl (J1 files untouched).
"""
import asyncio
import contextvars
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, Faithfulness

from src.generation.citations import MARKER
from src.generation.prompt import _block
from src.indexing.embed import BgeM3Embedder
from src.retrieval.schema import RetrievedChunk

HERE = Path("/app/data/eval/runs/2026-12-06_end_to_end")
SCORES, RAW = HERE / "ragas_scores.jsonl", HERE / "judge_raw.jsonl"
MODEL, PRICE, EFFORT = "gpt-6.2-sol", (2.00, 10.00), "low"
OPENAI_CAP, PRIOR = 3.50, 0.5657  # PRIOR: OpenAI spend on 2026-12-06 before J1 (J0 retry + diagnosis included)
PARALLEL = 3
J2 = sys.argv[1:2] == ["j2"]
EST_PER_ITEM = 2.5648 / 55  # J1 mean cost per item, the projection before the first J2 item finishes
if J2:
    SCORES, RAW = HERE / "ragas_scores_j2.jsonl", HERE / "judge_raw_j2.jsonl"
    OPENAI_CAP, PRIOR = 3.75, 3.1305  # PRIOR: OpenAI cumulative 2026-12-06 after J1
state = {"finished": 0, "in_flight": 0, "stop": None}
KEYS = ("model", "temperature", "top_p", "max_tokens", "max_completion_tokens", "reasoning_effort", "n")
where = contextvars.ContextVar("where", default=("", ""))
spend = {"usd": 0.0}


def earlier_spend():  # J1 spend already recorded by an interrupted run
    return sum(json.loads(l).get("usd", 0) for l in open(RAW, encoding="utf-8")) if RAW.exists() else 0.0


class Guarded(httpx.AsyncHTTPTransport):
    """Refuses to send at the cap; rewrites each request for GPT-6.2 Sol; records usage per request (safe in parallel)."""

    async def handle_async_request(self, req):
        if PRIOR + spend["usd"] >= OPENAI_CAP:
            raise RuntimeError(f"judge guard: OpenAI cumulative {PRIOR + spend['usd']:.4f} reached USD {OPENAI_CAP}")
        body = json.loads(req.content or b"{}")
        asked = {k: body.get(k) for k in KEYS}
        if "max_tokens" in body:
            body["max_completion_tokens"] = body.pop("max_tokens")
        body.pop("temperature", None)
        body.pop("top_p", None)
        body["reasoning_effort"] = EFFORT
        headers = [(k, v) for k, v in req.headers.items() if k.lower() != "content-length"]
        resp = await super().handle_async_request(httpx.Request(req.method, req.url, headers=headers, content=json.dumps(body).encode()))
        await resp.aread()
        data = json.loads(resp.content or b"{}")
        u = data.get("usage") or {}
        usd = (u.get("prompt_tokens", 0) * PRICE[0] + u.get("completion_tokens", 0) * PRICE[1]) / 1e6
        spend["usd"] += usd
        msg = ((data.get("choices") or [{}])[0].get("message") or {})
        item, metric = where.get()
        with open(RAW, "a", encoding="utf-8") as f:
            f.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "item": item, "metric": metric,
                                "status": resp.status_code, "requested_by_ragas": asked, "sent": {k: body.get(k) for k in KEYS},
                                "input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0),
                                "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), "usd": usd,
                                "messages": body.get("messages"), "reply": msg.get("content") or msg.get("tool_calls"),
                                "error": data.get("error") if resp.status_code != 200 else None}, ensure_ascii=False) + "\n")
        return resp


class Bge(BaseRagasEmbedding):
    """Local bge-m3 dense vectors (no cost), the project's own embedder."""

    def __init__(self):
        super().__init__()
        self.model = BgeM3Embedder()

    def embed_text(self, text, **kw):
        return self.model.encode([text])[0][0]

    async def aembed_text(self, text, **kw):
        return self.embed_text(text)


def items():
    store = {c["chunk_id"]: c for f in ("chunks", "award_chunks") for c in map(json.loads, open(f"/app/data/processed/{f}.jsonl", encoding="utf-8"))}
    src, want = ("records_run3.jsonl", "unseen_v1") if J2 else ("records_run1.jsonl", "gold_v2")
    rows = [r for r in map(json.loads, open(HERE / src, encoding="utf-8"))
            if r["set"] == want and r["scope"] == "in_scope" and r["reference_answer"] and (r["answer"] or {}).get("status") == "answered"]
    out = []
    for r in sorted(rows, key=lambda r: r["order"]):
        chunks = [RetrievedChunk(**store[c], added_because=why) for c, why in r["retrieval"]["chunks"]]
        position = {c.chunk_id: n for n, c in enumerate(chunks, start=1)}
        blocks = {c.chunk_id: _block(n, c, position) for n, c in enumerate(chunks, start=1)}
        out.append({"id": r["id"], "order": r["order"], "user_input": r["question"], "reference": r["reference_answer"],
                    "response": MARKER.sub("", r["answer"]["answer"]), "all_blocks": list(blocks.values()),
                    "top5_blocks": [blocks[c] for c in r["retrieval"]["top5"]], "n_blocks": len(blocks)})
    return out


async def judge(it, metrics, sem):
    async with sem:
        if J2:  # projected-cost guard: this item plus the ones already running, at the observed mean
            per = spend["usd"] / state["finished"] if state["finished"] else EST_PER_ITEM
            if state["stop"] or PRIOR + spend["usd"] + per * (state["in_flight"] + 1) > OPENAI_CAP:
                state["stop"] = state["stop"] or f"projected {PRIOR + spend['usd'] + per * (state['in_flight'] + 1):.4f} > USD {OPENAI_CAP}"
                print(f"{it['id']:12} NOT JUDGED: {state['stop']}", flush=True)
                return None
            state["in_flight"] += 1
        rec = {"id": it["id"], "order": it["order"], "n_blocks": it["n_blocks"], "n_top5": len(it["top5_blocks"]),
               "scores": {}, "errors": {}, "usd_by_metric": {}}
        args = {"faithfulness": dict(user_input=it["user_input"], response=it["response"], retrieved_contexts=it["all_blocks"]),
                "answer_relevancy": dict(user_input=it["user_input"], response=it["response"]),
                "context_precision_with_reference": dict(user_input=it["user_input"], reference=it["reference"], retrieved_contexts=it["top5_blocks"]),
                "context_recall": dict(user_input=it["user_input"], reference=it["reference"], retrieved_contexts=it["all_blocks"])}
        for m in metrics:
            where.set((it["id"], m.name))
            before = spend["usd"]
            try:
                rec["scores"][m.name] = (await m.ascore(**args[m.name])).value
            except Exception as e:  # recorded, never replaced
                rec["scores"][m.name] = None
                rec["errors"][m.name] = f"{type(e).__name__}: {str(e)[:400]}"
            rec["usd_by_metric"][m.name] = round(spend["usd"] - before, 5)  # approximate when items overlap
            if "judge guard" in rec["errors"].get(m.name, ""):
                break
        with open(SCORES, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if J2:
            state["in_flight"] -= 1
            state["finished"] += 1
        print(f"{it['id']:12} {json.dumps({k: (round(v, 3) if v is not None else None) for k, v in rec['scores'].items()})} "
              f"errors={list(rec['errors'])} J1 USD {spend['usd']:.4f}", flush=True)
        return rec


async def main():
    spend["usd"] = earlier_spend()
    done = {json.loads(l)["id"] for l in open(SCORES, encoding="utf-8")} if SCORES.exists() else set()
    todo = [it for it in items() if it["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to judge; spent so far in this part USD {spend['usd']:.4f}", flush=True)
    if J2:
        assert len(done) + len(todo) == 12, len(done) + len(todo)
        if PRIOR + spend["usd"] + EST_PER_ITEM * len(todo) > OPENAI_CAP:
            sys.exit(f"J2 not started: projected {PRIOR + spend['usd'] + EST_PER_ITEM * len(todo):.4f} > USD {OPENAI_CAP}")
    key = next(l.split("=", 1)[1].strip().strip('"').strip("'") for l in open("/app/.env") if l.split("=", 1)[0].strip() == "OPENAI_API_KEY")
    client = AsyncOpenAI(api_key=key, max_retries=2, http_client=httpx.AsyncClient(timeout=300, transport=Guarded()))
    llm = llm_factory(MODEL, client=client, max_tokens=8192)
    metrics = [Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=Bge()), ContextPrecisionWithReference(llm=llm), ContextRecall(llm=llm)]
    sem = asyncio.Semaphore(PARALLEL)
    await asyncio.gather(*(judge(it, metrics, sem) for it in todo))
    print(f"{'J2' if J2 else 'J1'} finished{' (STOPPED: ' + state['stop'] + ')' if state['stop'] else ''}: USD {spend['usd']:.4f}; "
          f"OpenAI cumulative 2026-12-06 USD {PRIOR + spend['usd']:.4f}", flush=True)


asyncio.run(main())
