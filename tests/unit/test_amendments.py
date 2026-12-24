"""Tests for src/ingestion/amendments.py.

Fixture lines are copied from extract_pages() output over Act A1754; the
comments give the printed page.
"""
import pathlib

import pytest
import yaml

from src.ingestion import amendments


class TestReadTitle:
    @pytest.mark.parametrize(
        "title, action, targets",
        [
            ("Amendment of section 84", "amend", ["84"]),  # p.21
            ("Substitution of section 2b", "substitute", ["2B"]),  # p.8
            ("Deletion of sections 8c, 8d and 8e", "delete", ["8C", "8D", "8E"]),  # p.9
            ("New sections 19a and 19b", "insert", ["19A", "19B"]),  # p.16
            ("New section 10d", "insert", ["10D"]),  # p.15
            ("Deletion of Chapter XIa", "delete_chapter", ["Chapter XIA"]),  # p.20
            ("Amendment of Chapter XIb", "amend_heading", ["Chapter XIB"]),  # p.21
            ("New Part IVa", "insert_part", ["Part IVA"]),  # p.39
            ("Substitution of Schedule", "substitute_schedule", ["SCHEDULE"]),  # p.83
            ("General amendments", "general", []),  # p.3
            ("Saving and transitional", "other", []),  # p.88
        ],
    )
    def test_titles(self, title, action, targets):
        assert amendments.read_title(title) == (action, targets)


class TestNarrowing:
    def test_a_named_subsection_narrows_the_link(self):
        # p.9: "Subsection 8i(1) of the Ordinance is amended—"
        assert amendments.narrow_target("Subsection 8i(1) of the Ordinance is amended—") == ("8I", "(1)", None)

    def test_an_instruction_paragraph_naming_a_subsection(self):
        # p.21: "(a) by substituting for subsection (1) the following subsection:"
        assert amendments.narrow_target("(a)\t by substituting for subsection (1) the following subsection:") == (
            None, "(1)", None
        )

    def test_a_named_definition_narrows_the_link(self):
        # p.4: "(iii) in the definition of “confinement”, by substituting ..."
        assert amendments.narrow_target("(iii)\t in the definition of “confinement”, by substituting") == (
            None, None, "confinement"
        )

    def test_an_insertion_after_a_definition_does_not_target_it(self):
        # p.4: inserting "apprentice" after "agricultural undertaking" leaves
        # "agricultural undertaking" itself unchanged.
        text = "(i)\t by inserting after the definition of “agricultural undertaking” the following"
        assert amendments.narrow_target(text) == (None, None, None)


class TestNamedTargets:
    """A short A1754 section is one chunk; its instructions name the subsections it changes (2026-11-27)."""

    def test_s24_names_four_subsections_and_ignores_quoted_new_wording(self):
        # A1754 s.24 (Cap. 76 s.84), abridged: (c)(i) puts "subsection (1)" inside quotes as new wording.
        text = ("Section 84 of the Ordinance is amended— (a) by substituting for subsection (1) the following "
                "subsection: “(1) Every female employee shall be entitled to maternity leave for a period of "
                "not less than ninety-eight consecutive days.”; (b) by substituting for subsection (2) the "
                "following subsection: “(2) ...”; (c) in subsection (7)— (i) by substituting for the words "
                "“this section” the words “subsection (1)”; and (d) by substituting for subsection (11) the "
                "following subsection: “(11) ...”.")
        assert amendments.named_targets(text) == {"(1)": "change", "(2)": "change", "(7)": "change", "(11)": "change"}

    def test_marginal_note_and_insertions_name_nothing(self):
        # A1754 s.34 (Cap. 76 s.105)
        text = ("Section 105 of the Ordinance is amended— (a) in the marginal note, by inserting after the word "
                "“work” the words “and working at night”; (b) in subsection (1), by substituting for the words "
                "“forty-eight” wherever appearing the words “forty-five”; and (c) in subsection (10), by "
                "inserting after the word “rates” the words “and prescribing matters relating to working at night”.")
        assert amendments.named_targets(text) == {"(1)": "change", "(10)": "change"}

    def test_deleting_a_subsection(self):
        # A1754 s.6 (Cap. 76 s.7) and s.5 (Cap. 76 s.3)
        assert amendments.named_targets("Section 7 of the Ordinance is amended by deleting subsection (2).") == {
            "(2)": "delete"}
        text = "Section 3 of the Ordinance is amended— (a) in subsection (2)— (i) by substituting ...; and (b) by deleting subsection (3)."
        assert amendments.named_targets(text) == {"(2)": "change", "(3)": "delete"}

    def test_a_paragraph_reference_names_its_subsection(self):
        # A1754 s.7 (Cap. 76 s.8A) and s.57 (b)
        assert amendments.named_targets("The Ordinance is amended by substituting for paragraph 8a(2)(b) the "
                                        "following paragraph: “(b) a contractor ...”.") == {"(2)": "change"}
        assert amendments.named_targets("(b) in paragraph (2)(b), by substituting for the word “post”") == {"(2)": "change"}

    def test_a_lead_in_naming_one_subsection(self):
        # A1754 s.33 (Cap. 76 s.104): the lettered paragraphs are inside subsection (1)
        text = "Section 104 of the Ordinance is amended in subsection (1)— (a) in paragraph (a)— (i) by substituting"
        assert amendments.named_targets(text) == {"(1)": "change"}

    def test_inserting_after_a_subsection_changes_nothing(self):
        # A1754 s.71(c) (Cap. 76 s.130O); A1754 s.19 (b)
        assert amendments.named_targets("(c) by inserting after subsection (2) the following subsection: “(2a) ...”") == {}
        assert amendments.only_inserts("(c) by inserting after subsection (2) the following subsection: “(2a) ...”")
        assert not amendments.only_inserts("(a) in the marginal note, by substituting for the word “worker”; (b) in subsection (1)")

    def test_inserting_words_into_the_text_is_a_change(self):
        # A1754 s.56 (Cap. 76 s.127): new words inside the existing wording
        assert not amendments.only_inserts("Section 127 of the Ordinance is amended by inserting after the words "
                                           "“under section 8a” the words “, 9d or 19a”.")

    def test_marginal_note_only_is_not_a_change_to_the_text(self):
        assert amendments.only_inserts("Section 9 is amended in the marginal note, by substituting for the word "
                                       "“worker” the word “employee”.")


def _chunk(chunk_id, section, subsection):
    return {"chunk_id": chunk_id, "section": section, "subsection": subsection, "status": "in_force",
            "chapter": None, "defined_term": None}


def _source(chunk_id, content, action="amend", targets=("84",), narrow=(None, None, None)):
    return {"chunk_id": chunk_id, "content": content, "amendment_action": action, "target_sections": list(targets),
            "amends": [], "_narrow": narrow, "_inserts_definition": False, "_deletes_whole": False}


class TestLinkNarrowsToNamedSubsections:
    def _section(self):
        return [_chunk(f"S84_{n}", "84", f"({n})") for n in range(1, 6)]

    def test_only_named_subsections_are_superseded(self):
        principal = self._section()
        amending = [_source("A_s24", "Section 84 is amended— (a) by substituting for subsection (1) the following "
                                     "subsection: “(1) ...”; (b) in subsection (4), by deleting the word “male”.")]
        amendments.link(principal, amending)
        status = {c["chunk_id"]: (c["status"], c["amended_by"]) for c in principal}
        assert status["S84_1"] == ("superseded", ["A_s24"]) and status["S84_4"] == ("superseded", ["A_s24"])
        assert status["S84_2"] == ("in_force", []) and status["S84_5"] == ("in_force", [])
        assert amending[0]["amends"] == ["S84_1", "S84_4"]

    def test_a_deleted_subsection_is_deleted(self):
        principal = self._section()
        amendments.link(principal, [_source("A_s6", "Section 84 is amended by deleting subsection (2).")])
        s2 = next(c for c in principal if c["chunk_id"] == "S84_2")
        assert (s2["status"], s2["deleted_by"]) == ("deleted", "Act A1754")
        assert {c["status"] for c in principal if c["chunk_id"] != "S84_2"} == {"in_force"}

    def test_a_pure_insertion_links_nothing(self):
        principal = self._section()
        amending = [_source("A_s71_c", "(c) by inserting after subsection (2) the following subsection: “(2a) ...”")]
        amendments.link(principal, amending)
        assert {c["status"] for c in principal} == {"in_force"} and amending[0]["amends"] == []

    def test_a_named_subsection_missing_from_the_section_falls_back_to_the_whole_section(self):
        principal = self._section()
        report = amendments.link(principal, [_source("A_x", "Section 84 is amended in subsection (9), by deleting")])
        assert {c["status"] for c in principal} == {"superseded"}
        assert report["fallback_whole_section"] == ["A_x"]

    def test_no_named_subsection_keeps_the_whole_section(self):
        principal = self._section()
        amendments.link(principal, [_source("A_y", "Section 84 is amended by substituting for the words “sixty” the words “ninety-eight”.")])
        assert {c["status"] for c in principal} == {"superseded"}

    def test_a_substituted_section_is_still_wholly_superseded(self):
        principal = self._section()
        amendments.link(principal, [_source("A_s40", "Section 84 is substituted— “84. (1) ... (2) in subsection (1) ...”",
                                            action="substitute")])
        assert {c["status"] for c in principal} == {"superseded"}


CONFIG = yaml.safe_load(pathlib.Path("config/config.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def linked():
    docs = {d["id"]: d for d in CONFIG["corpus"]["documents"]}
    raw = pathlib.Path(CONFIG["corpus"]["raw_dir"])
    if not (raw / docs["sarawak_amendment_act_2025"]["file"]).exists():
        pytest.skip("source PDFs not present")
    from src.ingestion import schedules, sections

    principal, _ = sections.parse_document(docs["labour_ordinance_sarawak"], raw)
    principal += schedules.parse_document_schedules(docs["labour_ordinance_sarawak"], CONFIG)
    amending, report = amendments.parse_amending_act(docs["sarawak_amendment_act_2025"], CONFIG)
    link_report = amendments.link(principal, amending)
    return (
        {c["chunk_id"]: c for c in principal},
        {c["chunk_id"]: c for c in amending},
        report,
        link_report,
    )


@pytest.mark.corpus
class TestAgainstTheRealCorpus:
    def test_all_75_sections_are_found(self, linked):
        _, _, report, _ = linked
        assert report["sections"] == 75
        assert report["missing"] == []

    def test_maternity_leave_example_from_claude_md(self, linked):
        # Cap. 76 s.84 says sixty days; A1754 s.24 substitutes the scheme.
        principal, amending, _, _ = linked
        s84_1 = principal["SWK76_s84_1"]
        assert s84_1["status"] == "superseded"
        assert s84_1["amended_by"]
        assert all(a.startswith("A1754_s24") for a in s84_1["amended_by"])
        source = amending[s84_1["amended_by"][0]]
        assert "SWK76_s84_1" in source["amends"]

    def test_a_definition_level_link(self, linked):
        principal, _, _, _ = linked
        confinement = next(c for c in principal.values() if c.get("defined_term") == "confinement")
        assert confinement["status"] == "superseded"
        assert any(a.startswith("A1754_s3") for a in confinement["amended_by"])

    def test_a_deleted_definition_is_its_own_chunk_and_link(self, linked):
        # p.6: "(ix) by deleting the definition of “family”;" is short but is
        # the only record of the deletion, so it must not be merged away.
        principal, _, _, _ = linked
        family = principal["SWK76_s2_1_def_family"]
        assert family["status"] == "deleted" and family["deleted_by"] == "Act A1754"
        assert family["amended_by"] == ["A1754_s3_a_ix"]

    def test_inserting_a_definition_changes_nothing_that_exists(self, linked):
        # (iv) inserts "constructional contractor" after "confinement";
        # (xvii) inserts after the *deleted* definition of "ship".
        _, amending, _, _ = linked
        assert amending["A1754_s3_a_iv"]["amends"] == []
        assert amending["A1754_s3_a_xvii"]["amends"] == []

    def test_roman_sub_paragraphs_are_not_read_as_letters(self, linked):
        # "(i)" under "(a)" must not be taken as the ninth lettered paragraph.
        _, amending, _, _ = linked
        ids = [c for c in amending if c.startswith("A1754_s3_")]
        assert "A1754_s3_a_ii" in ids and "A1754_s3_ii" not in ids

    def test_a_sub_paragraph_inherits_its_parents_target(self, linked):
        # "(d) in subsection (6)—" / "(i) by inserting after the word ..."
        _, amending, _, _ = linked
        assert amending["A1754_s3_d"]["amends"] == ["SWK76_s2_6"]

    def test_deleted_sections_are_marked_deleted_by_a1754(self, linked):
        principal, _, _, _ = linked
        for section in ("8C", "8D", "8E"):
            chunks = [c for c in principal.values() if c["section"] == section]
            assert chunks, section
            assert all(c["status"] == "deleted" and c["deleted_by"] == "Act A1754" for c in chunks)

    def test_part_iva_is_split_per_inserted_section_and_not_in_force(self, linked):
        _, amending, _, _ = linked
        part = [c for c in amending.values() if c["section"] == "52"]
        assert len(part) > 20
        assert all(c["status"] == "not_yet_in_force" for c in part)
        assert any(c["inserts"] == ["122A"] for c in part)

    def test_everything_else_in_a1754_is_in_force(self, linked):
        _, amending, _, _ = linked
        others = [c for c in amending.values() if c["section"] != "52"]
        assert {c["status"] for c in others} == {"in_force"}

    def test_s84_only_the_amended_subsections_are_superseded(self, linked):
        # A1754 s.24 changes s.84(1), (2), (7) and (11) only (investigation note 2026-11-24).
        principal, _, _, _ = linked
        s84 = {c["subsection"]: c["status"] for c in principal.values() if c["section"] == "84"}
        assert {sub for sub, status in s84.items() if status == "superseded"} == {"(1)", "(2)", "(7)", "(11)"}
        assert principal["SWK76_s84_5"]["amended_by"] == []

    def test_s105_only_subsections_1_and_10(self, linked):
        principal, _, _, _ = linked
        s105 = {c["subsection"] for c in principal.values() if c["section"] == "105" and c["status"] == "superseded"}
        assert s105 == {"(1)", "(10)"}

    def test_deleted_subsections_are_deleted_not_superseded(self, linked):
        principal, _, _, _ = linked
        s7 = {c["subsection"]: c["status"] for c in principal.values() if c["section"] == "7"}
        assert s7["(2)"] == "deleted" and s7["(1)"] == "in_force"
        s3 = {c["subsection"]: c["status"] for c in principal.values() if c["section"] == "3"}
        assert s3["(3)"] == "deleted" and s3["(2)"] == "superseded" and s3["(1)"] == "in_force"

    def test_words_inserted_into_s127_supersede_it(self, linked):
        principal, _, _, _ = linked
        assert {c["status"] for c in principal.values() if c["section"] == "127"} == {"superseded"}

    def test_new_subsections_and_marginal_notes_leave_the_text_in_force(self, linked):
        # A1754 s.20 / s.48 insert subsections into s.74C / s.119A; s.30 changes only s.101's marginal note.
        principal, _, _, _ = linked
        for section in ("74C", "119A", "101"):
            assert {c["status"] for c in principal.values() if c["section"] == section} == {"in_force"}, section

    def test_unchanged_sections_are_untouched(self, linked):
        principal, _, _, _ = linked
        assert principal["SWK76_s1"]["status"] == "in_force"
        assert principal["SWK76_s1"]["amended_by"] == []

    def test_every_link_resolves(self, linked):
        principal, amending, _, link_report = linked
        for c in amending.values():
            for target in c["amends"]:
                assert target in principal, (c["chunk_id"], target)
        for c in principal.values():
            for source in c["amended_by"]:
                assert source in amending, (c["chunk_id"], source)
        assert link_report["unresolved"] == []
