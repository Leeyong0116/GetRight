"""Summarise a gold answer run: the automatic checks, and which answers to read by eye.

    docker compose run --rm ml python -m scripts.answer_run_summary <answers.jsonl> [<answers.jsonl> ...]

With two or more files it also lists the items whose status differs from the first file
(a repeat run on the same retrieval measures how repeatable the generator is).

For each run (output of src.generation.run on the gold set) it prints:
  1. scope outcomes: in-scope answered, out-of-scope not answered;
  2. traceability checks: answers with invalid markers, non-current law, section names in
     the prose, awards stated as rules; answers with no citation;
  3. region leaks (a Sabah / Sarawak question citing the EA or an award that applies it, or a
     Peninsular question citing Sabah / Sarawak law) and whether an expected provision is cited.
It ends with a "read first" list per run. Nothing here judges whether the content is correct
(traceability, not verification): that is the manual reading of a sample.

Writes data/eval/runs/<answers file stem>_summary.json next to each run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

GOLD = Path("data/eval/gold_set.jsonl")
AWARDS = Path("data/processed/award_chunks.jsonl")
REGION_JURISDICTIONS = {"peninsular": {"Peninsular Malaysia and Labuan"}, "sabah": {"Sabah"}, "sarawak": {"Sarawak"}}
CHECKS = ("invalid_markers", "non_current_citations", "provision_mentions", "award_rule_sentences")


def _leaks(region: str | None, citations: list[dict], ea_awards: set[str]) -> bool:
    if region not in REGION_JURISDICTIONS:
        return False
    allowed = REGION_JURISDICTIONS[region] | {"Malaysia"}
    for c in citations:
        if c["jurisdiction"] not in allowed:
            return True
        if region in ("sabah", "sarawak") and c["chunk_id"].rsplit("_p", 1)[0] in ea_awards:
            return True
    return False


def summarise(rows: list[dict], gold: dict[str, dict], ea_awards: set[str]) -> dict:
    """Counts and item lists for one run. `ea_awards`: award doc ids that apply the Employment Act."""
    read = {k: [] for k in ("out_of_scope_answered", "in_scope_declined", "no_expected_provision",
                            "region_leaks", "answered_without_citation")}
    checks = {k: [] for k in CHECKS}
    counts = {"in_scope": 0, "in_answered": 0, "out_of_scope": 0, "out_not_answered": 0, "hit": 0}
    models = set()
    for row in rows:
        item, answer = gold[row["id"]], row["answer"]
        answered, cited = answer["status"] == "answered", answer["citations"]
        if answer.get("generator"):
            models.add(f"{answer['generator']['model']} / {answer['generator']['prompt_version']}")
        if item["scope_class"] == "in_scope":
            counts["in_scope"] += 1
            if answered:
                counts["in_answered"] += 1
                if {c["chunk_id"] for c in cited} & set(item["expected_chunk_ids"]):
                    counts["hit"] += 1
                else:
                    read["no_expected_provision"].append(row["id"])
            else:
                read["in_scope_declined"].append(row["id"])
        elif item["scope_class"] == "out_of_scope":
            counts["out_of_scope"] += 1
            if answered:
                read["out_of_scope_answered"].append(row["id"])
            else:
                counts["out_not_answered"] += 1
        if answered and not cited:
            read["answered_without_citation"].append(row["id"])
        if _leaks(item["region"], cited, ea_awards):
            read["region_leaks"].append(row["id"])
        for name in CHECKS:
            if answer["checks"].get(name):
                checks[name].append(row["id"])
    return {
        "generator": sorted(models),
        "items": len(rows),
        "in_scope_answered": f"{counts['in_answered']}/{counts['in_scope']}",
        "out_of_scope_not_answered": f"{counts['out_not_answered']}/{counts['out_of_scope']}",
        "cites_an_expected_provision": f"{counts['hit']}/{counts['in_answered']}",
        "checks": checks,
        "read_first": read,
    }


def status_changes(first: list[dict], other: list[dict]) -> dict[str, tuple[str, str]]:
    """Items whose answer status differs between two runs: {id: (status in first, status in other)}."""
    before = {row["id"]: row["answer"]["status"] for row in first}
    return {row["id"]: (before[row["id"]], row["answer"]["status"]) for row in other
            if row["id"] in before and before[row["id"]] != row["answer"]["status"]}


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main(paths: list[str]) -> None:
    if not paths:
        raise SystemExit(__doc__)
    gold = {item["id"]: item for item in _load(GOLD)}
    ea_awards = {c["doc_id"] for c in _load(AWARDS) if "Employment Act 1955" in c["statutes_applied"]}
    for name in paths:
        path = Path(name)
        s = summarise(_load(path), gold, ea_awards)
        out = path.with_name(f"{path.stem}_summary.json")
        out.write_text(json.dumps(s, indent=2), encoding="utf-8")
        print(f"\n=== {path.name}  ({', '.join(s['generator'])})")
        print(f"  in scope answered            {s['in_scope_answered']}   (higher is better)")
        print(f"  out of scope not answered    {s['out_of_scope_not_answered']}   (higher is better)")
        print(f"  answered in scope citing an expected provision  {s['cites_an_expected_provision']}")
        print("  answers flagged by a check (0 is best):")
        for check, ids in s["checks"].items():
            print(f"    {check:28} {len(ids):3}  {' '.join(ids)}")
        print("  read first:")
        for group, ids in s["read_first"].items():
            print(f"    {group:28} {len(ids):3}  {' '.join(ids)}")
        print(f"  -> {out}")
    first = _load(Path(paths[0]))
    for name in paths[1:]:
        changes = status_changes(first, _load(Path(name)))
        print(f"\n=== status changes {Path(paths[0]).name} -> {Path(name).name}: {len(changes)}")
        for item, (before, after) in changes.items():
            print(f"    {item:12} {before} -> {after}")


if __name__ == "__main__":
    main(sys.argv[1:])
