"""Tests for src/retrieval/schema.py."""
import pytest
from pydantic import ValidationError

from src.retrieval.schema import RetrievalResult, RetrievedChunk

CHUNK = {
    "chunk_id": "SWK76_s84_1", "citation": "Labour Ordinance (Sarawak), s. 84(1)",
    "statute": "Labour Ordinance (Sarawak)", "act_number": "Sarawak Cap. 76", "section": "84",
    "subsection": "(1)", "section_title": "Maternity leave", "chunk_type": "provision",
    "jurisdiction": "Sarawak", "status": "superseded", "content": "Every female worker ...",
    "source_page": 61, "source_url": None, "source_version": "incorporating amendments up to 31 July 2006",
    "amended_by": ["A1754_s24"], "amends": None, "in_force_notes": None, "cross_references_external": [],
    "parse_rule": "subsection",  # extra chunk fields are ignored
}


def test_built_from_a_chunk_with_retrieval_fields():
    item = RetrievedChunk.from_chunk(CHUNK, score=0.97, rank=1, added_because="retrieved")
    assert item.citation == "Labour Ordinance (Sarawak), s. 84(1)"
    assert item.amended_by == ["A1754_s24"]
    assert item.score == 0.97 and item.rank == 1 and item.linked_from is None


def test_null_lists_in_the_chunk_become_empty_lists():
    item = RetrievedChunk.from_chunk(CHUNK, added_because="retrieved")
    assert item.amends == [] and item.in_force_notes == []


def test_expansion_chunk_has_no_rank_and_names_its_trigger():
    item = RetrievedChunk.from_chunk(CHUNK, added_because="amended_by", linked_from="A1754_s24")
    assert item.rank is None and item.score is None and item.linked_from == "A1754_s24"


def test_unknown_reason_is_rejected():
    with pytest.raises(ValidationError):
        RetrievedChunk.from_chunk(CHUNK, added_because="because")


def test_result_round_trips_through_json():
    result = RetrievalResult(
        query="maternity leave", region="sarawak", mode="hybrid_rerank", gate_enabled=True,
        jurisdictions_searched=["Sarawak", "Malaysia"], jurisdictions_found=["Sarawak"],
        multiple_jurisdictions=False, abstained=False, abstain_reason=None, detected_language="en",
        gate_score=0.97, threshold=0.1, statutes_held=["Employment Act 1955 (Act 265)"],
        chunks=[RetrievedChunk.from_chunk(CHUNK, score=0.97, rank=1, added_because="retrieved")],
        expansions_dropped=0, index_version="abc123",
    )
    assert RetrievalResult.model_validate_json(result.model_dump_json()) == result


def test_unknown_mode_is_rejected():
    with pytest.raises(ValidationError):
        RetrievalResult(
            query="q", region=None, mode="agentic", gate_enabled=True, jurisdictions_searched=None,
            jurisdictions_found=[], multiple_jurisdictions=False, abstained=True,
            abstain_reason="no_candidates", detected_language=None, gate_score=None, threshold=None,
            statutes_held=[], chunks=[], expansions_dropped=0, index_version="v",
        )


# A3: Industrial Court award chunks (no section, doc_type "award").
AWARD = {
    "chunk_id": "ICA2025_1806_p17", "doc_id": "ICA2025_1806", "doc_type": "award", "chunk_type": "award_paragraph",
    "statute": "Industrial Court Award No. 1806 of 2025", "citation": "Award No. 1806 of 2025, para 17",
    "case_name": "Siti Azmah binti Mat Taib v Trapia Malaysia Sdn. Bhd.", "case_number": "10/4-1123/24",
    "award_number": "1806 of 2025", "award_date": "2025-11-25", "chairman": "Zulhelmy bin Hasan",
    "venue": "Ipoh, Perak", "paragraph": 17, "section": None, "section_title": "Evaluation of Evidence & Findings",
    "content": "On the issue of whether the Claimant's dismissal was with just cause or excuse ...",
    "statutes_applied": ["Industrial Relations Act 1967"], "cross_references_internal": [],
    "cross_references_external": [], "jurisdiction": "Malaysia", "status": "in_force",
    "source_version": "handed down 25 November 2025", "source_page": 7, "source_page_end": 7, "source_url": None,
    "source_file": "Award_1806-2025_Siti Azmah Binti Mat Taib.pdf",
}


def test_an_award_chunk_keeps_its_award_fields():
    item = RetrievedChunk.from_chunk(AWARD, score=0.6, added_because="award")
    assert item.doc_type == "award" and item.section is None and item.rank is None
    assert item.case_name == "Siti Azmah binti Mat Taib v Trapia Malaysia Sdn. Bhd."
    assert (item.award_number, item.paragraph, item.award_date) == ("1806 of 2025", 17, "2025-11-25")
    assert item.statutes_applied == ["Industrial Relations Act 1967"] and item.venue == "Ipoh, Perak"


def test_a_statute_chunk_is_doc_type_statute_with_no_award_fields():
    item = RetrievedChunk.from_chunk(CHUNK, added_because="retrieved")
    assert item.doc_type == "statute" and item.case_name is None and item.statutes_applied == []
