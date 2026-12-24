"""Experiment D, J1 summary (offline, no API). Reads ragas_scores.jsonl and judge_raw.jsonl; writes judge_summary.json.
Faithfulness 0 verdicts are split by a fixed text rule: a statement about what GetRight / the sources did not find
("not find", "does not answer", "no provision", "do not ...") versus every other statement. Not a correction of the score:
the reported RAGAS score is unchanged; the split only shows how much the abstention-style sentences cost.
Run (repo root): python3 -I data/eval/runs/2026-12-06_end_to_end/summarise_judge.py   (add "j2" for the stage 2 files,
which writes judge_summary_j2.json; the J1 output is untouched)
"""
import json
import re
import sys
import statistics
from pathlib import Path

HERE = Path("data/eval/runs/2026-12-06_end_to_end")
SUF = "_j2" if sys.argv[1:2] == ["j2"] else ""
ABSENCE = re.compile(r"getright|did not find|does not find|no provision|do(?:es)? not (?:answer|say|address|cover|set out|state|provide)", re.I)
rows = [json.loads(l) for l in open(HERE / f"ragas_scores{SUF}.jsonl", encoding="utf-8")]
raw = [json.loads(l) for l in open(HERE / f"judge_raw{SUF}.jsonl", encoding="utf-8")]
metrics = ["faithfulness", "answer_relevancy", "context_precision_with_reference", "context_recall"]


def stats(vals):
    vals = [v for v in vals if v is not None and v == v]  # drops None and NaN
    return {"n": len(vals), "mean": round(statistics.mean(vals), 3) if vals else None,
            "median": round(statistics.median(vals), 3) if vals else None, "min": round(min(vals), 3) if vals else None}


verdicts = []  # (item, statement, verdict, reason) from the faithfulness NLI replies
for c in raw:
    if c["metric"] != "faithfulness" or not isinstance(c["reply"], str):
        continue
    try:
        st = json.loads(c["reply"]).get("statements") or []
    except json.JSONDecodeError:
        continue
    verdicts += [(c["item"], s["statement"], s["verdict"], s.get("reason", "")) for s in st if isinstance(s, dict) and "verdict" in s]
zeros = [v for v in verdicts if v[2] == 0]
absence = [v for v in zeros if ABSENCE.search(v[1])]
out = {
    "items": len(rows), "items_with_errors": {r["id"]: r["errors"] for r in rows if r["errors"]},
    "usd":  round(sum(c["usd"] for c in raw), 4), "calls": len(raw), "rejected_calls": sum(c["status"] != 200 for c in raw),
    "metrics": {m: stats([r["scores"].get(m) for r in rows]) for m in metrics},
    "faithfulness_statements": {"total": len(verdicts), "verdict_0": len(zeros), "verdict_0_absence_statements": len(absence),
                                "items_with_absence_zero": sorted({v[0] for v in absence})},
    "lowest": {m: sorted(((r["scores"].get(m), r["id"]) for r in rows if r["scores"].get(m) is not None), key=lambda x: x[0])[:5] for m in metrics},
    "faithfulness_zero_statements_not_absence": [{"item": v[0], "statement": v[1], "reason": v[3]} for v in zeros if v not in absence],
}
(HERE / f"judge_summary{SUF}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in out.items() if k != "faithfulness_zero_statements_not_absence"}, indent=1, ensure_ascii=False))
print(len(out["faithfulness_zero_statements_not_absence"]), "other 0 statements (listed in judge_summary.json)")
