# Run: docker compose run --rm ml python -m scripts.prompt_experiment contexts [gold]      (loads the models: stop the API first)
#      docker compose run --rm ml python -m scripts.prompt_experiment answers <arm> [gold] [run]  (an arm of PROMPTS; resumable)
#      docker compose run --rm ml python -m scripts.prompt_experiment compare [gold] [run | all]
#      docker compose run --rm ml python -m scripts.prompt_experiment blind [dev2 | dev3]
"""Prompt selection on the development set (plan docs/plans/2026-12-02-answer-readability-two-shot.md).

Items: the 25 dev questions (data/eval/dev_questions.jsonl) and the 11 single-turn regression cases of
scripts/query_understanding_eval.py. Gold v2 is never used here (it is the final evaluation).

contexts: each item once through the frozen front end (language gate, query understanding, retrieval with
          the 0.0325 gate) -> <DATE>_prompt_dev_contexts.jsonl. Every arm answers these saved results, so
          the arms differ only in the prompt.
answers:  one arm on the saved contexts (same model, thinking on, temperature, seed) ->
          <DATE>_prompt_dev_answers_<arm>.jsonl. Items already in the file are skipped.
compare:  the automatic measures per arm (plan Section 4) -> <DATE>_prompt_dev_comparison.json.
blind:    pairs for the blind reading, arm labels hidden and order shuffled (seed fixed):
          <DATE>_prompt_dev_blind_pairs.md (all pairs, for Claude), <DATE>_prompt_dev_blind_author15.md
          (15 random pairs for the author, to read BEFORE Claude's judgments) and
          <DATE>_prompt_dev_blind_key.json (which arm is A / B: do not open before judging).

gold: the same steps on gold v2 (77 items), the final evaluation AFTER selection (decision file
      2026-12-02_prompt_dev_decision.md): the adopted m4-v8.2-2shot against m4-v6, the `main` baseline ->
      <DATE>_prompt_gold-v2_*. Never used to choose or change a prompt. run 2 (the author's repeat, 2026-12-02)
      answers the same saved contexts again -> ..._answers_<arm>_run2.jsonl, ..._comparison_run2.json;
      "all" pools both runs -> ..._comparison_all.json. Run 1 files keep their original names.

dev2: the formatting-only variant check (plan docs/plans/2026-12-02-m4-v6-formatting-only.md): the fresh
      data/eval/dev_questions_v2.jsonl (24), m4-v6 against m4-v6-fmt, two runs -> <DATE>_prompt_dev2_*.
dev3: the final prompt experiment (plan docs/plans/2026-12-02-m4-v6-layout-only.md): the fresh
      data/eval/dev_questions_v3.jsonl (24), m4-v6 against m4-v6-layout, two runs -> <DATE>_prompt_dev3_*.

Items whose topic a demonstration covers (DEMO_TOPIC) are flagged and reported apart: the two-shot arm has
a worked answer for them. Traceability, not verification: nothing here judges legal correctness.
"""
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

RUNS = Path("data/eval/runs")
DATE = "2026-12-02"
ARMS = ("m4-v7", "m4-v8.2", "m4-v8.2-2shot")
PAIRS = (("m4-v8.2-2shot", "m4-v7"),)  # (new arm, the arm it must beat). Author 2026-12-02: m4-v8.2 failed, so 2-shot vs m4-v7 directly
SEED = 20261202
DEMO_TOPIC = {"dev_in_01", "reg_03", "dev_in_08", "reg_01"}  # annual leave (shot 1), pay cut / deductions (shot 2)
GOLD_ARMS = ("m4-v6", "m4-v8.2-2shot", "m4-v6-layout")  # m4-v6-layout: the deployed prompt, final evaluation 2026-12-02
DEV2_ARMS = ("m4-v6", "m4-v6-fmt")
# Fresh validation sets: questions file and arms (baseline first, candidate second).
FRESH = {"dev2": ("data/eval/dev_questions_v2.jsonl", DEV2_ARMS),
         "dev3": ("data/eval/dev_questions_v3.jsonl", ("m4-v6", "m4-v6-layout"))}


def _file(which, name):
    return RUNS / f"{DATE}_prompt_{ {'gold': 'gold-v2', 'dev2': 'dev2', 'dev3': 'dev3'}.get(which, 'dev') }_{name}"


def _answers_file(which, arm, run="1"):
    return _file(which, f"answers_{arm}.jsonl" if run == "1" else f"answers_{arm}_run{run}.jsonl")


CONTEXTS = _file("dev", "contexts.jsonl")


def _load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def items():
    from scripts.query_understanding_eval import REGRESSION
    out = [{"id": d["id"], "question": d["question"], "region": d["region"],
            "scope": "in" if d["in_scope"] else "out", "expect": None} for d in _load("data/eval/dev_questions.jsonl")]
    for n, (question, region, required, prefix) in enumerate(REGRESSION, start=1):
        scope = {"answered": "in", "not answered": "out"}.get(required, required)  # clarify / language: never generated
        out.append({"id": f"reg_{n:02d}", "question": question, "region": region, "scope": scope, "expect": prefix})
    return out


def gold_items():
    """Gold v2 with the expected chunk ids (an exact-id match, as in scripts/answer_run_summary.py)."""
    scope = {"in_scope": "in", "out_of_scope": "out"}
    return [{"id": g["id"], "question": g["question"], "region": g["region"], "scope": scope.get(g["scope_class"], g["scope_class"]),
             "expect": g["expected_chunk_ids"] if g["scope_class"] == "in_scope" else None} for g in _load("data/eval/gold_set_v2.jsonl")]


def fresh_items(which="dev2"):
    return [{"id": d["id"], "question": d["question"], "region": d["region"], "scope": "in" if d["in_scope"] else "out",
             "expect": d["expect"]} for d in _load(FRESH[which][0])]


def contexts(which="dev"):
    from src.api.engine import Engine
    path = _file(which, "contexts.jsonl")
    if path.exists():
        sys.exit(f"{path} exists: saved contexts are never rebuilt (every arm must answer the same ones)")
    engine = Engine.from_config()
    with open(path, "w", encoding="utf-8") as f:
        for item in (fresh_items(which) if which in FRESH else gold_items() if which == "gold" else items()):
            resolution = engine.resolve(item["question"], [])
            result = None
            if resolution.decision in ("unclear", "clarify"):
                outcome = resolution.decision
            else:
                result = engine.retrieve(resolution.query, item["region"])
                outcome = f"abstained:{result.abstain_reason}" if result.abstained else "context"
            row = {**item, "decision": resolution.decision, "understood": resolution.query, "outcome": outcome,
                   "result": result.model_dump() if result else None}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(item["id"], outcome, "|", resolution.query[:90], flush=True)


def answers(arm, which="dev", run="1"):
    import os
    import yaml
    from dotenv import load_dotenv
    from src.generation.answer import Answerer
    from src.generation.llm import build_chat_model
    from src.retrieval.schema import RetrievalResult
    load_dotenv()
    config = yaml.safe_load(Path("config/config.yaml").read_text(encoding="utf-8"))
    answerer = Answerer(build_chat_model(config["generation"], os.environ), config, prompt_version=arm)
    out = _answers_file(which, arm, run)
    done = {r["id"] for r in _load(out)} if out.exists() else set()
    todo = [r for r in _load(_file(which, "contexts.jsonl")) if r["outcome"] == "context" and r["id"] not in done]

    def run(row):
        result = RetrievalResult.model_validate(row["result"])
        return {"id": row["id"], "answer": answerer.answer(result, row["question"]).model_dump()}

    with ThreadPoolExecutor(4) as pool, open(out, "a", encoding="utf-8") as f:  # the same 4 workers for every arm
        for r in pool.map(run, todo):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(arm, r["id"], r["answer"]["status"], r["answer"]["generator"]["latency_ms"], "ms", flush=True)


def _pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))] if values else None


def _cites_expected(citations, expect):
    """expect: a chunk id prefix (regression cases) or a list of exact chunk ids (gold v2)."""
    cited = [c["chunk_id"] for c in citations]
    return any(c.startswith(expect) for c in cited) if isinstance(expect, str) else bool(set(cited) & set(expect))


LIMITATION = re.compile(r"GetRight (?:did not|could not|cannot|does not)|[Tt]he sources? (?:do|does) not|not among (?:these|the) sources")


def uncited_kinds(text):
    """The uncited count split by kind (it sums to citations._uncited_sentences; that count is unchanged).
    headings: "## " lines of 6+ words; limitation_statements: what GetRight did not find (rule 10 asks for
    them, with no marker); table_cells; other: the rest, to be read by hand (framing or an uncited legal claim)."""
    from src.generation.citations import MARKER, MIN_SENTENCE_WORDS, SENTENCE_BREAK, _uncited_sentences
    plain = "\n".join(line for line in text.splitlines() if not line.strip().startswith("|"))
    kinds = {"table_cells": _uncited_sentences(text) - _uncited_sentences(plain), "headings": 0,
             "limitation_statements": 0, "other": []}
    for line in plain.splitlines():
        for sentence in SENTENCE_BREAK.split(line.strip()):
            if (not sentence or sentence.endswith(":") or MARKER.search(sentence)
                    or len(re.findall(r"[A-Za-z]+", sentence)) < MIN_SENTENCE_WORDS):
                continue
            if sentence.startswith("#"):
                kinds["headings"] += 1
            elif LIMITATION.search(sentence):
                kinds["limitation_statements"] += 1
            else:
                kinds["other"].append(sentence)
    return kinds


def measures(rows, ctx, ea_awards):
    """The plan Section 4 measures for one arm. rows: {"id", "answer"}; ctx: id -> context row."""
    from scripts.answer_run_summary import _leaks
    from src.evaluation.copy_check import demonstration_copies
    from src.generation.prompt import DEMONSTRATIONS
    demos = [d.answer for d in DEMONSTRATIONS]
    answered = [r for r in rows if r["answer"]["status"] == "answered"]
    gens = [r["answer"]["generator"] for r in rows if r["answer"].get("generator")]
    lat = [g["latency_ms"] for g in gens]
    words = [len(r["answer"]["answer"].split()) for r in answered]
    scope = lambda s: [r for r in rows if ctx[r["id"]]["scope"] == s]
    expected = [r for r in rows if ctx[r["id"]]["expect"]]
    flagged = lambda check: [r["id"] for r in answered if r["answer"]["checks"].get(check)]
    copies = {r["id"]: c for r in answered if (c := demonstration_copies(r["answer"]["answer"], demos))}
    return {
        "generated": len(rows),
        "in_scope_answered": f"{sum(r['answer']['status'] == 'answered' for r in scope('in'))}/{len(scope('in'))}",
        "out_of_scope_answered": [r["id"] for r in scope("out") if r["answer"]["status"] == "answered"],
        "expected_cited": f"{sum(_cites_expected(r['answer']['citations'], ctx[r['id']]['expect']) for r in expected)}/{len(expected)}",
        "invalid_markers": flagged("invalid_markers"),
        "region_leaks": [r["id"] for r in answered if _leaks(ctx[r["id"]]["region"], r["answer"]["citations"], ea_awards)],
        "section_names_in_prose": flagged("provision_mentions"),
        "award_stated_as_rule": flagged("award_rule_sentences"),
        "uncited_per_answer": round(sum(r["answer"]["checks"]["uncited_sentences"] for r in answered) / max(len(answered), 1), 2),
        "uncited_breakdown": {k: sum(len(v) if isinstance(v, list) else v for v in [uncited_kinds(r["answer"]["answer"])[k] for r in answered])
                              for k in ("headings", "limitation_statements", "table_cells", "other")},
        "uncited_other": {r["id"]: o for r in answered if (o := uncited_kinds(r["answer"]["answer"])["other"])},
        "demonstration_copies": copies,  # WARNING: read each by hand (legal phrases can overlap by chance)
        "words": {"median": median(words) if words else None, "max": max(words, default=None)},
        "latency_ms": {"median": median(lat) if lat else None, "p95": _pct(lat, 0.95)},
        "tokens_median": {k: median(g.get(k) or 0 for g in gens) for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens")} if gens else {},
        "with_table": sum(bool(re.search(r"^\|.*\|\s*$", r["answer"]["answer"], re.M)) for r in answered),
        "with_bold": sum("**" in r["answer"]["answer"] for r in answered),
        "limits": sum(bool(r["answer"].get("limits")) for r in answered),
        "statuses": {r["id"]: r["answer"]["status"] for r in rows},
    }


def compare(which="dev", run="1"):
    ctx = {r["id"]: r for r in _load(_file(which, "contexts.jsonl"))}
    ea_awards = {c["doc_id"] for c in _load("data/processed/award_chunks.jsonl") if "Employment Act 1955" in c["statutes_applied"]}
    report = {"contexts": {o: sum(r["outcome"] == o for r in ctx.values()) for o in sorted({r["outcome"] for r in ctx.values()})},
              "demo_topic_items": sorted(DEMO_TOPIC)}
    for arm in FRESH[which][1] if which in FRESH else GOLD_ARMS if which == "gold" else ARMS:
        runs = ("1", "2") if run == "all" else (run,)
        rows = [row for n in runs for row in _load(_answers_file(which, arm, n))]  # "all": both runs pooled
        report[arm] = measures(rows, ctx, ea_awards)
        if which == "dev":
            report[arm + " (without demo-topic items)"] = measures([r for r in rows if r["id"] not in DEMO_TOPIC], ctx, ea_awards)
    out = _file(which, "comparison.json" if run == "1" else f"comparison_{'all' if run == 'all' else 'run' + run}.json")
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if "without" not in k}, indent=1, ensure_ascii=False)[:6000], "\n->", out)


def _sources(result):
    return "\n".join(f"- [{n}] {c['citation']} ({c.get('section_title') or c.get('case_name') or ''}): "
                     + " ".join(c["content"].split()) for n, c in enumerate(result["chunks"], start=1))


def _answer_md(answer):
    cites = "\n".join(f"  [{c['number']}] {c['citation']}" for c in answer["citations"])
    extra = "".join(f"\n\n{label}: {answer[key]}" for key, label in (("limits", "LIMITS"),) if answer.get(key))
    if answer.get("follow_up_questions"):
        extra += "\n\nFOLLOW-UPS: " + " | ".join(answer["follow_up_questions"])
    return f"{answer['answer']}{extra}\n\nCitations:\n{cites}"


def blind(which="dev"):
    arms, comparisons = (FRESH[which][1], (FRESH[which][1][::-1],)) if which in FRESH else (ARMS, PAIRS)
    ctx = {r["id"]: r for r in _load(_file(which, "contexts.jsonl"))}
    runs = {arm: {r["id"]: r["answer"] for r in _load(_answers_file(which, arm))} for arm in arms}  # run 1
    rng = random.Random(SEED)
    pairs = []
    for new, old in comparisons:
        for item_id in sorted(set(runs[new]) & set(runs[old])):
            if all(runs[a][item_id]["status"] == "answered" for a in arms):  # items answered by all arms
                a, b = rng.sample([new, old], 2)
                pairs.append({"comparison": f"{new} vs {old}", "item": item_id, "A": a, "B": b})
    rng.shuffle(pairs)
    for n, p in enumerate(pairs, start=1):
        p["pair"] = f"P{n:02d}"
    criteria = ("Judge each pair on: clarity; relevance to the user's concern; completeness relative to the sources "
                "(not to the law in general); repetition; handling of conditions, exceptions and missing evidence. "
                "Record A, B or tie, and one line why.")

    def write(path, chosen, title):
        parts = [f"# {title}\n\n{criteria}\n"]
        for p in chosen:
            row = ctx[p["item"]]
            parts.append(f"\n---\n\n## {p['pair']}\n\n**Question** ({row['region'] or 'no region'}): {row['question']}\n\n"
                         f"Searched as: {row['understood']}\n\n<details><summary>Sources given to the model</summary>\n\n"
                         f"{_sources(row['result'])}\n\n</details>\n\n### Answer A\n\n{_answer_md(runs[p['A']][p['item']])}\n\n"
                         f"### Answer B\n\n{_answer_md(runs[p['B']][p['item']])}\n\n**Preferred (A / B / tie):**\n\n**Why:**\n")
        Path(path).write_text("".join(parts), encoding="utf-8")

    write(_file(which, "blind_pairs.md"), pairs, f"Pairs (all, labels hidden), prompt experiment {which} 2026-12-02")
    if which == "dev":
        write(_file(which, "blind_author15.md"), sorted(rng.sample(pairs, min(15, len(pairs))), key=lambda p: p["pair"]),
              "Blind pairs for the author (15 random), prompt experiment 2026-12-02")
    _file(which, "blind_key.json").write_text(json.dumps(pairs, indent=1))
    print(len(pairs), "pairs ->", _file(which, "blind_pairs.md"))


if __name__ == "__main__":
    if sys.argv[1] == "answers":
        answers(*sys.argv[2:5])
    else:
        {"contexts": contexts, "compare": compare, "blind": blind}[sys.argv[1]](*sys.argv[2:4])
