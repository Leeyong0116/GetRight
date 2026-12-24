"""Tests for scripts/prompt_experiment.py: the per-arm measures (plan 2026-12-02, Section 4)."""
from scripts.prompt_experiment import items, measures
from src.generation.prompt import DEMONSTRATIONS

EA, SBH = "Peninsular Malaysia and Labuan", "Sabah"


def _row(item, text, status="answered", citations=(), uncited=0, latency=1000):
    return {"id": item, "answer": {
        "status": status, "answer": text, "limits": None, "citations": list(citations),
        "checks": {"invalid_markers": [], "uncited_sentences": uncited, "provision_mentions": [], "award_rule_sentences": 0},
        "generator": {"latency_ms": latency, "prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 2}}}


def test_measures():
    ctx = {"a": {"scope": "in", "region": "peninsular", "expect": "EA1955_s60E"},
           "b": {"scope": "in", "region": "sabah", "expect": None},
           "c": {"scope": "out", "region": None, "expect": None}}
    copied = DEMONSTRATIONS[0].answer.splitlines()[0]
    rows = [_row("a", "| x | y |\n|---|---|\n| 1 | **8 days** [1] |", citations=[{"chunk_id": "EA1955_s60E_1", "jurisdiction": EA}]),
            _row("b", copied, citations=[{"chunk_id": "EA1955_s60E_1", "jurisdiction": EA}], uncited=2, latency=3000),
            _row("c", None, status="insufficient_context")]
    m = measures(rows, ctx, ea_awards=set())
    assert m["in_scope_answered"] == "2/2" and m["out_of_scope_answered"] == [] and m["expected_cited"] == "1/1"
    assert m["region_leaks"] == ["b"] and m["uncited_per_answer"] == 1.0
    assert list(m["demonstration_copies"]) == ["b"]
    assert (m["with_table"], m["with_bold"]) == (1, 1)
    assert m["latency_ms"]["median"] == 1000


def test_items_are_the_dev_set_and_the_regression_cases():
    all_items = items()
    assert len(all_items) == 36 and len({i["id"] for i in all_items}) == 36
    assert {i["scope"] for i in all_items} == {"in", "out", "clarify", "language"}
    assert next(i for i in all_items if i["id"] == "reg_03")["question"] == "how many day annual leve i get"


def test_gold_items_carry_exact_expected_ids_and_match_them_exactly():
    from scripts.prompt_experiment import _cites_expected, gold_items
    gold = gold_items()
    assert len(gold) == 77 and {g["scope"] for g in gold} == {"in", "out", "external"}
    assert all(g["expect"] for g in gold if g["scope"] == "in") and not any(g["expect"] for g in gold if g["scope"] != "in")
    assert _cites_expected([{"chunk_id": "EA1955_s60E_1"}], ["EA1955_s60E_1"])
    assert not _cites_expected([{"chunk_id": "EA1955_s60E_1A"}], ["EA1955_s60E_1"])  # exact for gold, not a prefix
    assert _cites_expected([{"chunk_id": "EA1955_s60E_1A"}], "EA1955_s60E")


def test_uncited_kinds_split_the_unchanged_count():
    from scripts.prompt_experiment import uncited_kinds
    from src.generation.citations import _uncited_sentences
    text = ("## What your employer must pay you each month\n"
            "GetRight did not find a provision on the time limit for that claim.\n"
            "The sources also show how the process is started.\n"
            "Wages must be paid within seven days [1].\n\n"
            "| Service | Leave |\n|---|---|\n| Less than 2 years | 8 days |")
    kinds = uncited_kinds(text)
    assert (kinds["headings"], kinds["limitation_statements"], kinds["table_cells"]) == (1, 1, 1)
    assert kinds["other"] == ["The sources also show how the process is started."]
    assert 1 + 1 + 1 + len(kinds["other"]) == _uncited_sentences(text)


def test_dev2_items_are_the_fresh_set():
    from scripts.prompt_experiment import _file, fresh_items
    items = fresh_items("dev2")
    assert len(items) == 24 and sum(i["scope"] == "in" for i in items) == 16
    assert all(i["expect"] for i in items if i["scope"] == "in")
    assert _file("dev2", "contexts.jsonl").name == "2026-12-02_prompt_dev2_contexts.jsonl"
    assert _file("dev", "contexts.jsonl").name == "2026-12-02_prompt_dev_contexts.jsonl"


def test_dev3_is_the_final_experiment_set():
    from scripts.prompt_experiment import FRESH, _file, fresh_items
    items = fresh_items("dev3")
    assert len(items) == 24 and sum(i["scope"] == "in" for i in items) == 15
    assert FRESH["dev3"][1] == ("m4-v6", "m4-v6-layout")
    assert _file("dev3", "contexts.jsonl").name == "2026-12-02_prompt_dev3_contexts.jsonl"
