"""Tests for src/generation/citations.py."""
import pytest

from src.generation.citations import award_rule_sentences, resolve
from src.retrieval.schema import RetrievedChunk


def _blocks(n):
    return [RetrievedChunk(chunk_id=f"C{i}", citation=f"Act, s. {i}", statute="Act", chunk_type="provision",
                           jurisdiction="Sabah", status="in_force", content="text", source_page=i,
                           added_because="retrieved") for i in range(1, n + 1)]


def test_renumbers_by_first_use():
    blocks = _blocks(3)
    r = resolve("Leave is eight days [3]. Sick leave is fourteen days [1].", blocks)
    assert r.answer == "Leave is eight days [1]. Sick leave is fourteen days [2]."
    assert [(c.number, c.chunk_id) for c in r.citations] == [(1, "C3"), (2, "C1")]


def test_citations_copy_block_metadata():
    r = resolve("Leave is eight days [2].", _blocks(2))
    assert (r.citations[0].citation, r.citations[0].source_page) == ("Act, s. 2", 2)


def test_repeated_marker_keeps_its_number():
    r = resolve("A rule here [2]. Another rule here [3]. Back to the first [2].", _blocks(3))
    assert r.answer == "A rule here [1]. Another rule here [2]. Back to the first [1]."
    assert len(r.citations) == 2


@pytest.mark.parametrize("text, expected", [
    ("Rule [1, 3].", "Rule [1][2]."),
    ("Rule [1][3].", "Rule [1][2]."),
    ("Rule [1-3].", "Rule [1][2][3]."),
    ("Rule [ 2 ].", "Rule [1]."),
])
def test_group_and_range_forms(text, expected):
    assert resolve(text, _blocks(5)).answer == expected


def test_out_of_range_dropped_and_recorded():
    r = resolve("X is the rule [9].", _blocks(5))
    assert r.answer == "X is the rule."
    assert r.invalid_markers == [9] and r.citations == []


def test_partly_invalid_group_keeps_valid_numbers():
    r = resolve("X is the rule [2, 9].", _blocks(5))
    assert r.answer == "X is the rule [1]."
    assert r.invalid_markers == [9]


def test_zero_is_invalid():
    assert resolve("X is the rule [0].", _blocks(2)).invalid_markers == [0]


def test_uncited_sentences_counted():
    r = resolve("The rule is long and has no marker at all. Leave is eight days [1].", _blocks(1))
    assert r.uncited_sentences == 1


def test_marker_after_full_stop_counts_for_its_sentence():
    r = resolve("Leave is eight days for new employees. [1] Sick leave is fourteen days a year [1].", _blocks(1))
    assert r.uncited_sentences == 0


def test_short_lines_and_headings_not_counted():
    r = resolve("In Sabah:\n- Eight days a year [1].\nIn short, yes.", _blocks(1))
    assert r.uncited_sentences == 0


TABLE = ("You get eight to sixteen days a year [1].\n\n"
         "| Length of service | Paid annual leave | Sick leave |\n"
         "|---|:---:|---|\n")


def test_table_header_and_separator_not_counted():
    r = resolve(TABLE + "| Less than 2 years | 8 days [1] | 14 days [1] |", _blocks(1))
    assert r.uncited_sentences == 0


def test_table_each_unmarked_value_cell_counts():
    # The row label needs no marker; each value cell does, even when another cell in the row has one.
    r = resolve(TABLE + "| Less than 2 years | 8 days [1] | 14 days |\n| 5 years or more | 16 days | 22 days |",
                _blocks(1))
    assert r.uncited_sentences == 3


def test_table_empty_cells_and_extra_cells_not_counted():
    # Cells past the header width are not shown by the frontend, so they are not counted either.
    r = resolve(TABLE + "| Less than 2 years |  | - | extra text here |", _blocks(1))
    assert r.uncited_sentences == 0


def test_pipe_lines_without_separator_use_the_sentence_rule():
    r = resolve("| This line has no separator below it at all |\n| Short |", _blocks(1))
    assert r.uncited_sentences == 1


def test_text_after_a_table_uses_the_sentence_rule_again():
    r = resolve(TABLE + "| Less than 2 years | 8 days [1] | 14 days [1] |\n\nThe rule is long and has no marker at all.",
                _blocks(1))
    assert r.uncited_sentences == 1


@pytest.mark.parametrize("text, mention", [
    ("Under section 60E you get eight days [1].", "section 60E"),
    ("As s. 60E(1) says, eight days [1].", "s. 60E(1)"),
    ("The Employment Act 1955 gives eight days [1].", "Employment Act 1955"),
    ("Under reg. 6 the rate is ten days [1].", "reg. 6"),
])
def test_provision_mentions_flagged(text, mention):
    assert resolve(text, _blocks(1)).provision_mentions == [mention]


def test_no_mentions_in_clean_answer():
    assert resolve("You get eight days of paid leave a year [1].", _blocks(1)).provision_mentions == []


def test_unused_blocks_are_not_cited():
    r = resolve("Leave is eight days [2].", _blocks(5))
    assert [c.chunk_id for c in r.citations] == ["C2"]


# A4: award citations and the award-as-rule check


def _award_block():
    from tests.unit.test_retrieval_schema import AWARD
    return RetrievedChunk(**{**AWARD, "added_because": "award", "rank": None})


def test_award_citation_copies_award_fields():
    r = resolve("In one case the court held the employer must prove misconduct [2].", [*_blocks(1), _award_block()])
    c = r.citations[0]
    assert (c.doc_type, c.citation, c.case_name, c.award_number, c.award_date, c.paragraph) == (
        "award", "Award No. 1806 of 2025, para 17", "Siti Azmah binti Mat Taib v Trapia Malaysia Sdn. Bhd.",
        "1806 of 2025", "2025-11-25", 17)


def test_statute_citation_has_no_award_fields():
    c = resolve("Leave is eight days [1].", _blocks(1)).citations[0]
    assert c.doc_type == "statute" and c.case_name is None and c.paragraph is None


@pytest.mark.parametrize("text, expected", [
    ("The employer bears the burden of proving misconduct [2].", 1),
    ("In one case, the court held that the employer bears the burden [2].", 0),
    ("The Industrial Court found that the dismissal was without just cause [2].", 0),
    ("In that award the court said poor performance is not misconduct [2].", 0),
    ("Leave is eight days for every twelve months [1].", 0),          # statute only
    ("- The employer must warn the employee first [1][2].", 1),        # bullet citing both
    ("The employer must warn the employee first [2]. In one case the court found the warning was enough [2].", 1),
    # case wording seen in the m4-v4 demo run (2026-11-24)
    ("One Industrial Court decision stated that the burden is on the employer [2].", 0),
    ("- The same case stated that the employer must produce convincing evidence [2].", 0),
    ("That was a decision on the facts of one case, not a general rule [2].", 0),
    ("The sources also record a case on serious prolonged illness [2].", 0),
    ("They do show that in Industrial Court cases the employer had to prove poor performance [2].", 0),
    ("The Industrial Court decides the question afresh and may consider the inquiry [2].", 1),
])
def test_award_rule_sentences(text, expected):
    r = resolve(text, [*_blocks(1), _award_block()])
    assert award_rule_sentences(r.answer, r.citations) == expected
