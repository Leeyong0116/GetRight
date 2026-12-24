"""Check that two retrieval_eval runs gave the same statute results, item by item.

    python -m scripts.compare_retrieval_runs <before_records.jsonl> <after_records.jsonl>

Regression check for the award milestones A2 and A3 (plan
docs/plans/2026-11-13-a2-a3-award-index-and-lane.md): adding awards must not
move statute retrieval. Averages can hide a change (one item better, one
worse), so this compares every (mode, item) record: the ranked top k, the
final chunk list (top k + expansion) and the gate score. Award results
(`awards`, written since A3) are not compared; they did not exist before.

Exit status 1 if any record differs or the two runs hold different items.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

COMPARED = ("ranked", "final", "gate_score", "abstain_reason", "multiple_jurisdictions")


def load(path: str | Path) -> dict[tuple[str, str], dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return {(r["mode"], r["id"]): r for r in map(json.loads, handle) if r}


def compare(before: dict, after: dict) -> dict:
    """Missing / extra keys and, per shared record, the fields that differ."""
    differences = {}
    for key in sorted(before.keys() & after.keys()):
        changed = [f for f in COMPARED if before[key].get(f) != after[key].get(f)]
        if changed:
            differences[f"{key[0]} {key[1]}"] = changed
    return {
        "records": len(before.keys() & after.keys()),
        "missing": sorted(f"{m} {i}" for m, i in before.keys() - after.keys()),
        "extra": sorted(f"{m} {i}" for m, i in after.keys() - before.keys()),
        "differences": differences,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()
    result = compare(load(args.before), load(args.after))
    print(f"{result['records']} records compared on {', '.join(COMPARED)}")
    for label in ("missing", "extra"):
        if result[label]:
            print(f"{label}: {', '.join(result[label])}")
    for record, fields in result["differences"].items():
        print(f"DIFFERS  {record}: {', '.join(fields)}")
    same = not (result["missing"] or result["extra"] or result["differences"])
    print("identical" if same else f"{len(result['differences'])} records differ")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
