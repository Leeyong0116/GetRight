"""Tests for src/indexing/bm25.py."""
import json

import pytest

from src.indexing import bm25


def _chunk(chunk_id, citation, content, jurisdiction="Peninsular Malaysia and Labuan", title=None):
    return {"chunk_id": chunk_id, "citation": citation, "section_title": title,
            "content": content, "jurisdiction": jurisdiction}


class TestTokenize:
    def test_section_ids_stay_whole(self):
        # "60E" must not become "60" + "e", or "section 60E" matches every
        # chunk that mentions section 60.
        assert "60e" in bm25.tokenize("Employment Act 1955, s. 60E")

    def test_a_subsection_reference_also_yields_its_section(self):
        tokens = bm25.tokenize("s. 2(1)")
        assert "2(1)" in tokens and "2" in tokens

    def test_lettered_subsections(self):
        assert "60i(1a)" in bm25.tokenize("s. 60I(1A)")

    def test_stopwords_and_case(self):
        assert bm25.tokenize("The Employee shall be ALLOWED") == ["employee", "shall", "allowed"]


class TestIndexText:
    def test_citation_and_title_are_searchable_but_content_leads(self):
        text = bm25.index_text(_chunk("EA1955_s60E_1", "Employment Act 1955, s. 60E(1)",
                                      "An employee shall be entitled to paid annual leave", title="Annual leave"))
        assert "60E(1)" in text and "Annual leave" in text and "paid annual leave" in text


class TestSearch:
    CHUNKS = [
        _chunk("EA_60E", "Employment Act 1955, s. 60E(1)", "paid annual leave of eight days", title="Annual leave"),
        _chunk("EA_60D", "Employment Act 1955, s. 60D(1)", "paid holiday at his ordinary rate of pay", title="Holidays"),
        _chunk("SBH_104D", "Labour Ordinance (Sabah), s. 104D(1)", "paid annual leave of eight days",
               jurisdiction="Sabah", title="Annual leave"),
        _chunk("IRA_5", "Industrial Relations Act 1967, s. 5(1)", "no employer shall dismiss a workman for joining a trade union",
               jurisdiction="Malaysia"),
    ]

    def test_finds_by_words(self):
        index = bm25.Bm25Index.build(self.CHUNKS)
        assert index.search("annual leave", k=2)[0][0] in {"EA_60E", "SBH_104D"}

    def test_finds_by_section_number(self):
        index = bm25.Bm25Index.build(self.CHUNKS)
        assert index.search("section 60E", k=1)[0][0] == "EA_60E"

    def test_a_jurisdiction_filter_excludes_other_territories(self):
        index = bm25.Bm25Index.build(self.CHUNKS)
        hits = index.search("annual leave", k=5, jurisdictions=["Sabah", "Malaysia"])
        assert [chunk_id for chunk_id, _ in hits if chunk_id.startswith("EA")] == []
        assert hits[0][0] == "SBH_104D"

    def test_no_matching_words_returns_nothing(self):
        index = bm25.Bm25Index.build(self.CHUNKS)
        assert index.search("boss fired me", k=5) == []

    def test_ties_are_broken_by_chunk_id_so_results_are_stable(self):
        index = bm25.Bm25Index.build(self.CHUNKS)
        first = index.search("paid annual leave of eight days", k=5)
        assert first == index.search("paid annual leave of eight days", k=5)
        tied = [c for c, s in first if s == first[0][1]]
        assert tied == sorted(tied)

    def test_save_and_load_round_trip(self, tmp_path):
        index = bm25.Bm25Index.build(self.CHUNKS)
        index.save(tmp_path)
        loaded = bm25.Bm25Index.load(tmp_path)
        assert loaded.search("section 60E", k=3) == index.search("section 60E", k=3)


class TestDocumentFilter:
    """Award lane (A3): awards are filtered by document, since all share the jurisdiction "Malaysia"."""
    CHUNKS = [
        dict(_chunk("ICA_1_p1", "Award No. 1 of 2025, para 1", "the dismissal was without just cause",
                    jurisdiction="Malaysia"), doc_id="ICA_1"),
        dict(_chunk("ICA_2_p1", "Award No. 2 of 2025, para 1", "the dismissal was with just cause",
                    jurisdiction="Malaysia"), doc_id="ICA_2"),
    ]

    def test_doc_ids_limit_the_hits(self):
        index = bm25.Bm25Index.build(self.CHUNKS)
        assert [c for c, _ in index.search("dismissal just cause", k=5, doc_ids=["ICA_2"])] == ["ICA_2_p1"]

    def test_no_doc_filter_returns_all(self):
        index = bm25.Bm25Index.build(self.CHUNKS)
        assert {c for c, _ in index.search("dismissal just cause", k=5)} == {"ICA_1_p1", "ICA_2_p1"}

    def test_doc_ids_survive_save_and_load(self, tmp_path):
        bm25.Bm25Index.build(self.CHUNKS).save(tmp_path)
        loaded = bm25.Bm25Index.load(tmp_path)
        assert [c for c, _ in loaded.search("dismissal", k=5, doc_ids=["ICA_1"])] == ["ICA_1_p1"]

    def test_an_index_saved_before_doc_ids_still_loads(self, tmp_path):
        bm25.Bm25Index.build(TestSearch.CHUNKS).save(tmp_path)
        meta = json.loads((tmp_path / "chunks.json").read_text(encoding="utf-8"))
        meta.pop("doc_ids")
        (tmp_path / "chunks.json").write_text(json.dumps(meta), encoding="utf-8")
        loaded = bm25.Bm25Index.load(tmp_path)
        assert loaded.search("section 60E", k=1)[0][0] == "EA_60E"
        with pytest.raises(ValueError):
            loaded.search("section 60E", k=1, doc_ids=["x"])

    def test_statute_scores_do_not_depend_on_doc_ids(self):
        """The statute BM25 rebuilt by A2 must score exactly as the one built before doc ids existed."""
        plain = bm25.Bm25Index.build(TestSearch.CHUNKS)
        with_ids = bm25.Bm25Index.build([dict(c, doc_id="d") for c in TestSearch.CHUNKS])
        for query in ("annual leave", "section 60E", "dismiss a workman"):
            assert plain.search(query, k=5) == with_ids.search(query, k=5)
