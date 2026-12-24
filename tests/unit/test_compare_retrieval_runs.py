"""Tests for scripts/compare_retrieval_runs.py (the A2 / A3 regression check)."""
from scripts.compare_retrieval_runs import compare


def _record(mode="hybrid_rerank", item="JTKSM-01", **fields):
    base = {"mode": mode, "id": item, "ranked": ["a", "b"], "final": ["a", "b", "c"], "gate_score": 0.9,
            "abstain_reason": None, "multiple_jurisdictions": False}
    return {(mode, item): {**base, **fields}}


def test_identical_runs_have_no_differences():
    result = compare(_record(), _record())
    assert result == {"records": 1, "missing": [], "extra": [], "differences": {}}


def test_a_reordered_ranking_is_a_difference():
    result = compare(_record(), _record(ranked=["b", "a"]))
    assert result["differences"] == {"hybrid_rerank JTKSM-01": ["ranked"]}


def test_a_changed_gate_score_is_a_difference():
    assert compare(_record(), _record(gate_score=0.91))["differences"] == {"hybrid_rerank JTKSM-01": ["gate_score"]}


def test_award_results_are_not_compared():
    assert compare(_record(), _record(awards=[{"chunk_id": "ICA2025_1806_p17", "score": 0.5}]))["differences"] == {}


def test_missing_and_extra_items_are_reported():
    result = compare({**_record(item="A"), **_record(item="B")}, {**_record(item="B"), **_record(item="C")})
    assert result["missing"] == ["hybrid_rerank A"] and result["extra"] == ["hybrid_rerank C"]
