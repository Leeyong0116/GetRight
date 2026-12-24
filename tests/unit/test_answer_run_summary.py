"""Tests for scripts/answer_run_summary.py (gold run summary, automatic levels 1 to 3)."""
from scripts.answer_run_summary import status_changes, summarise

EA, SBH, MY = "Peninsular Malaysia and Labuan", "Sabah", "Malaysia"


def _gold(item, scope="in_scope", region="peninsular", expected=("EA1955_s60E_1",)):
    return {item: {"id": item, "scope_class": scope, "region": region, "expected_chunk_ids": list(expected)}}


def _citation(chunk_id, jurisdiction=EA):
    return {"chunk_id": chunk_id, "jurisdiction": jurisdiction, "citation": chunk_id}


def _answer(item, status="answered", citations=(), **checks):
    return {"id": item, "answer": {
        "status": status, "citations": list(citations),
        "checks": {"invalid_markers": [], "uncited_sentences": 0, "provision_mentions": [],
                   "non_current_citations": [], "award_rule_sentences": 0, **checks},
        "generator": {"model": "m", "prompt_version": "v"} if status != "abstained" else None}}


def test_scope_outcomes():
    gold = {**_gold("A"), **_gold("B"), **_gold("C", "out_of_scope"), **_gold("D", "out_of_scope")}
    rows = [_answer("A", citations=[_citation("EA1955_s60E_1")]), _answer("B", "abstained"),
            _answer("C", "insufficient_context"), _answer("D", citations=[_citation("X")])]
    s = summarise(rows, gold, ea_awards=set())
    assert s["in_scope_answered"] == "1/2" and s["out_of_scope_not_answered"] == "1/2"
    assert s["read_first"]["in_scope_declined"] == ["B"]
    assert s["read_first"]["out_of_scope_answered"] == ["D"]


def test_expected_provision_hit_and_miss():
    gold = {**_gold("A"), **_gold("B")}
    rows = [_answer("A", citations=[_citation("EA1955_s60E_1")]), _answer("B", citations=[_citation("EA1955_s60A_1")])]
    s = summarise(rows, gold, ea_awards=set())
    assert s["cites_an_expected_provision"] == "1/2" and s["read_first"]["no_expected_provision"] == ["B"]


def test_region_leaks():
    gold = {**_gold("A", region="sabah"), **_gold("B", region="sabah"), **_gold("C", region="peninsular"),
            **_gold("D", region=None)}
    rows = [_answer("A", citations=[_citation("EA1955_s12_1", EA)]),                       # EA for Sabah
            _answer("B", citations=[_citation("IRA1967_s20_1", MY), _citation("ICA2025_1942_p95", MY)]),  # EA award
            _answer("C", citations=[_citation("SBH67_s12_1", SBH)]),                         # Sabah for Peninsular
            _answer("D", citations=[_citation("SBH67_s12_1", SBH), _citation("EA1955_s12_1", EA)])]  # no region: fine
    s = summarise(rows, gold, ea_awards={"ICA2025_1942"})
    assert s["read_first"]["region_leaks"] == ["A", "B", "C"]


def test_checks_are_counted_per_answer():
    gold = {**_gold("A"), **_gold("B")}
    rows = [_answer("A", citations=[_citation("EA1955_s60E_1")], invalid_markers=[7], award_rule_sentences=2),
            _answer("B", citations=[], provision_mentions=["s. 60E"])]
    s = summarise(rows, gold, ea_awards=set())
    assert s["checks"]["invalid_markers"] == ["A"] and s["checks"]["award_rule_sentences"] == ["A"]
    assert s["checks"]["provision_mentions"] == ["B"] and s["read_first"]["answered_without_citation"] == ["B"]


def test_status_changes_between_two_runs():
    first = [_answer("A"), _answer("B", "insufficient_context"), _answer("C", "abstained")]
    second = [_answer("A", "insufficient_context"), _answer("B", "insufficient_context"), _answer("C", "abstained")]
    assert status_changes(first, second) == {"A": ("answered", "insufficient_context")}
