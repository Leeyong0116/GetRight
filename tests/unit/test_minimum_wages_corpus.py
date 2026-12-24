"""Minimum wages corpus expansion (2026-11-30): Act 732, Act A1748, Minimum Wages Order 2024.

Plan: docs/plans/2026-11-28-act-732-and-a1748.md. Unit tests for the three small parser
additions, then corpus tests on the real PDFs (skipped when the sources are absent):
table extraction, page selection, temporal applicability and citation accuracy.
"""
import pathlib

import pytest
import yaml

from src.ingestion.extract import wage_table_text
from src.ingestion.pipeline import apply_status_overrides

CONFIG = yaml.safe_load(pathlib.Path("config/config.yaml").read_text(encoding="utf-8"))
DOCS = {d["id"]: d for d in CONFIG["corpus"]["documents"]}
RAW = pathlib.Path(CONFIG["corpus"]["raw_dir"])

# Rows as PyMuPDF's find_tables() reads the para 3(1) table (P.U. (A) 376, printed page 7).
ROWS_1700 = [
    ["Minimum Wages Rate", None, None, None, None],
    ["Monthly", "Daily", None, None, "Hourly"],
    ["RM1,700", "Number of working days in a week", None, None, "RM8.72"],
    [None, "6", "5", "4", None],
    [None, "RM65.38", "RM78.46", "RM98.08", None],
]
TEXT_1700 = ("Minimum Wages Rate: Monthly RM1,700. Daily, by number of working days in a week: "
             "6 days RM65.38; 5 days RM78.46; 4 days RM98.08. Hourly RM8.72.")
TEXT_1500 = ("Minimum Wages Rate: Monthly RM1,500. Daily, by number of working days in a week: "
             "6 days RM57.69; 5 days RM69.23; 4 days RM86.54. Hourly RM7.21.")


class TestWageTableText:
    def test_values_exactly_as_printed(self):
        assert wage_table_text(ROWS_1700) == TEXT_1700

    def test_rows_after_the_table_are_ignored(self):
        # On printed page 8 find_tables() runs on into the text of para 5(2).
        overrun = ROWS_1700 + [["", None, None, None, None],
                               ["(2) In relation to an employee who is not paid basic wages", None, None, None, None]]
        assert wage_table_text(overrun) == TEXT_1700

    def test_an_unexpected_layout_fails_loudly(self):
        with pytest.raises(ValueError):
            wage_table_text([["Something else", None], ["a", "b"]])


class TestStatusOverrides:
    def _chunks(self):
        return [{"chunk_id": f"X_p{n}", "doc_id": "x", "section": str(n), "status": "in_force",
                 "amended_by": [], "in_force_notes": []} for n in (4, 5)]

    def test_sets_status_link_and_note_on_the_named_section(self):
        chunks = self._chunks()
        apply_status_overrides(chunks, {"id": "x", "status_overrides": [
            {"section": "4", "status": "superseded", "amended_by": ["X_p5"], "note": "Para 4 had effect to 31 July 2025."}]})
        p4, p5 = chunks
        assert (p4["status"], p4["amended_by"], p4["in_force_notes"]) == (
            "superseded", ["X_p5"], ["Para 4 had effect to 31 July 2025."])
        assert (p5["status"], p5["amended_by"]) == ("in_force", [])

    def test_an_override_naming_no_chunk_is_an_error(self):
        with pytest.raises(ValueError):
            apply_status_overrides(self._chunks(), {"id": "x", "status_overrides": [{"section": "9", "status": "superseded"}]})


def _need(*ids):
    for doc_id in ids:
        if doc_id not in DOCS or not (RAW / DOCS[doc_id]["file"]).exists():
            pytest.skip(f"{doc_id} not in the registry or its PDF is absent")


@pytest.fixture(scope="module")
def order():
    _need("minimum_wages_order_2024")
    from src.ingestion import sections
    chunks, report = sections.parse_document(DOCS["minimum_wages_order_2024"], RAW)
    apply_status_overrides(chunks, DOCS["minimum_wages_order_2024"])
    return {c["chunk_id"]: c for c in chunks}, report


@pytest.fixture(scope="module")
def act_732():
    _need("national_wages_consultative_council_act_2011", "nwcc_amendment_act_2025")
    from src.ingestion import amendments, sections
    principal, report = sections.parse_document(DOCS["national_wages_consultative_council_act_2011"], RAW)
    amending, _ = amendments.parse_amending_act(DOCS["nwcc_amendment_act_2025"], CONFIG)
    links = amendments.link(principal, amending)
    return {c["chunk_id"]: c for c in principal}, {c["chunk_id"]: c for c in amending}, report, links


@pytest.mark.corpus
class TestMinimumWagesOrder:
    def test_one_chunk_per_paragraph_with_paragraph_citations(self, order):
        chunks, report = order
        assert list(chunks) == [f"MWO2024_p{n}" for n in range(1, 7)]
        assert report["missing"] == []
        assert chunks["MWO2024_p3"]["citation"] == "Minimum Wages Order 2024, para. 3"
        assert {c["jurisdiction"] for c in chunks.values()} == {"Malaysia"}

    def test_each_table_sits_in_its_paragraph_between_1_and_2(self, order):
        chunks, _ = order
        for para, table in (("3", TEXT_1700), ("4", TEXT_1500), ("5", TEXT_1700)):
            content = chunks[f"MWO2024_p{para}"]["content"]
            assert content.count("Minimum Wages Rate:") == 1, para
            assert content.index("shall be as follows:") < content.index(table) < content.index("(2) In relation to"), para

    def test_every_subparagraph_marker_survives(self, order):
        # "(2)" opens printed page 8; the Malay pages once taught the header finder to drop it.
        chunks, _ = order
        for para in ("3", "4", "5"):
            content = chunks[f"MWO2024_p{para}"]["content"]
            assert content.index("(1)") < content.index("(2)") < content.index("(3)"), para

    def test_employer_conditions_stay_with_the_rates(self, order):
        chunks, _ = order
        assert "five or more employees" in chunks["MWO2024_p3"]["content"]
        assert "Malaysia Standard Classification of Occupations (MASCO)" in chunks["MWO2024_p3"]["content"]
        for para in ("4", "5"):
            assert "less than five employees" in chunks[f"MWO2024_p{para}"]["content"]

    def test_only_the_english_pages_with_printed_page_numbers(self, order):
        chunks, _ = order
        text = " ".join(c["content"] for c in chunks.values())
        for absent in ("Perintah", "pekerja", "Kadar", "PIKM", "Made 2 December", "SIM CHEE KEONG", "KSM/PUU",
                       "P.U. (A) 376", "MINIMUM WAGES ORDER 2024"):
            assert absent not in text, absent
        pages = {c["source_page"] for c in chunks.values()} | {c["source_page_end"] for c in chunks.values()}
        assert pages <= {6, 7, 8, 9}
        assert (chunks["MWO2024_p3"]["source_page"], chunks["MWO2024_p3"]["source_page_end"]) == (6, 7)

    def test_the_expired_rate_is_superseded_by_paragraph_5(self, order):
        chunks, _ = order
        p4 = chunks["MWO2024_p4"]
        assert p4["status"] == "superseded" and p4["amended_by"] == ["MWO2024_p5"]
        assert p4["in_force_notes"] == ["Paragraph 4 has effect for the period from 1 February 2025 to 31 July 2025."]
        assert {chunks[f"MWO2024_p{n}"]["status"] for n in (1, 2, 3, 5, 6)} == {"in_force"}


@pytest.mark.corpus
class TestAct732AndA1748:
    def test_all_61_sections_and_no_end_matter(self, act_732):
        principal, _, report, _ = act_732
        assert report["expected"] == 61 and report["missing"] == []
        text = " ".join(c["content"] for c in principal.values())
        assert "LIST OF AMENDMENTS" not in text and "LIST OF SECTIONS AMENDED" not in text

    def test_the_closing_title_block_is_not_in_any_provision(self, act_732):
        # "LAWS OF MALAYSIA / Act 732 / NATIONAL WAGES ..." heads the end matter (reprint p.40);
        # A1748 repeats its title block at the foot of its last page.
        principal, amending, _, _ = act_732
        assert principal["NWCC2011_s61"]["content"].endswith("the rights and obligations of the Council.")
        assert amending["A1748_s2"]["content"].endswith("Sarawak Labour Ordinance [Cap. 76];’.")

    def test_citations_and_nationwide_jurisdiction(self, act_732):
        principal, _, _, _ = act_732
        s24 = principal["NWCC2011_s24_2"]
        assert s24["citation"] == "National Wages Consultative Council Act 2011, s. 24(2)"
        assert "shall be substituted with any rates not lower than the minimum wages rates" in s24["content"]
        assert {c["jurisdiction"] for c in principal.values()} == {"Malaysia"}

    def test_a1748_supersedes_only_the_contract_of_service_definition(self, act_732):
        principal, amending, _, links = act_732
        definition = principal["NWCC2011_s2_def_contract_of_service"]
        assert definition["status"] == "superseded" and definition["amended_by"] == ["A1748_s2"]
        assert [c for c in principal.values() if c["status"] != "in_force"] == [definition]
        assert amending["A1748_s2"]["status"] == "in_force" and amending["A1748_s2"]["commencement"] == "2025-08-01"
        assert links["unresolved"] == [] and links["superseded"] == 1


@pytest.mark.corpus
def test_the_expired_rate_reaches_the_model_as_not_current(order):
    """Para 4 (RM1,500) is labelled superseded with para 5 named, expansion brings para 5,
    and citing para 4 alone is a non-current citation (existing mechanisms, no new status)."""
    from src.generation.answer import _non_current
    from src.generation.prompt import build_prompt
    from src.retrieval.expand import Expander
    from src.retrieval.schema import RetrievalResult, RetrievedChunk

    chunks, _ = order
    full = {k: {**c, "amended_by": c.get("amended_by", []), "amends": []} for k, c in chunks.items()}
    added = Expander(full).expand(["MWO2024_p4"]).added
    assert [(a.chunk_id, a.added_because) for a in added] == [("MWO2024_p5", "amendment_of")]

    blocks = [RetrievedChunk.from_chunk(full["MWO2024_p4"], score=0.9, rank=1, added_because="retrieved"),
              RetrievedChunk.from_chunk(full["MWO2024_p5"], added_because="amendment_of", linked_from="MWO2024_p4")]
    result = RetrievalResult(query="minimum wage for a small employer", region="sabah", mode="hybrid_rerank",
                             gate_enabled=True, jurisdictions_searched=["Sabah", "Malaysia"], jurisdictions_found=["Malaysia"],
                             multiple_jurisdictions=False, abstained=False, abstain_reason=None, detected_language="en",
                             gate_score=0.9, threshold=0.0325, statutes_held=[], chunks=blocks, expansions_dropped=0,
                             index_version="test")
    context = build_prompt(result, {}).variables["context"]
    assert "Minimum Wages Order 2024, para. 4 | " in context
    assert "| Malaysia | SUPERSEDED, amended by MWO2024_p5 (see block 2)\n" in context
    assert "Paragraph 4 has effect for the period from 1 February 2025 to 31 July 2025." in context
    assert _non_current([blocks[0]], {"MWO2024_p4"}) == ["MWO2024_p4"]
    assert _non_current(blocks, {"MWO2024_p4", "MWO2024_p5"}) == []
