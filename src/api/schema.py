"""Typed request and response models for the M5 API.

Answer and citations stay separate typed fields. Provision is the full text of
one cited chunk for the source panel; it is copied from chunk metadata and
exposes none of the parser's internal fields (parse_rule, row_id, doc_id...).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

from src.retrieval.schema import DocType

Region = Literal["peninsular", "sabah", "sarawak"]

MAX_QUERY_CHARS = 2000
MAX_HISTORY_TURNS = 2
MAX_HISTORY_ANSWER_CHARS = 1000
MAX_HISTORY_CITATIONS = 10


class HistoryTurn(BaseModel):
    """One earlier turn of a conversation, kept in the browser and sent back with a follow-up.
    Used only to resolve what the follow-up refers to (src/generation/condense.py); never a source."""
    question: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    answer: str | None = Field(default=None, max_length=MAX_HISTORY_ANSWER_CHARS)
    citations: list[Annotated[str, StringConstraints(max_length=300)]] = Field(
        default_factory=list, max_length=MAX_HISTORY_CITATIONS)


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    region: Region | None = None
    # Follow-up questions (2026-11-30): the last turns of this conversation, oldest first.
    # Empty (the default, and every first question) means the single-turn path, unchanged.
    history: list[HistoryTurn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)

    @field_validator("query", mode="before")
    @classmethod
    def _strip(cls, value):
        return value.strip() if isinstance(value, str) else value


class ApiError(BaseModel):
    code: str
    message: str


class Meta(BaseModel):
    """What the abstention notice and the Help page need: statutes and territories."""
    statutes_held: list[str]
    regions: dict[str, list[str]]        # region -> jurisdictions whose law applies there
    disclaimer: str
    index_version: str
    prompt_version: str
    model: str


_LIST_FIELDS = (
    "cross_references_internal",
    "cross_references_external",
    "in_force_notes",
    "amended_by",
    "amends",
    "section_chunk_ids",
    "statutes_applied",
)


class Provision(BaseModel):
    chunk_id: str
    citation: str
    statute: str
    act_number: str | None = None
    part: str | None = None
    part_title: str | None = None
    chapter: str | None = None          # Sabah and Sarawak group sections in Chapters
    chapter_title: str | None = None
    section: str | None = None
    section_title: str | None = None
    subsection: str | None = None
    chunk_type: str
    jurisdiction: str
    status: str
    deleted_by: str | None = None
    commencement: str | None = None     # A1754 chunks: when the provision starts (null: in force or unknown)
    amendment_action: str | None = None  # A1754 chunks: what the amendment does
    content: str
    source_version: str | None = None
    source_page: int | None = None
    source_page_end: int | None = None
    source_url: str | None = None
    cross_references_internal: list[str] = []
    cross_references_external: list[str] = []
    in_force_notes: list[str] = []
    amended_by: list[str] = []
    amends: list[str] = []
    # Every chunk of the same section, in order, so the panel can show the
    # whole section around the cited subsection.
    section_chunk_ids: list[str] = []
    # The PDF this chunk was parsed from, served by the API, at its page (plan 2026-12-08).
    pdf_url: str | None = None
    # Industrial Court awards (A4): the source panel header. A statute provision keeps the defaults.
    doc_type: DocType = "statute"
    case_name: str | None = None
    case_number: str | None = None
    award_number: str | None = None
    award_date: str | None = None
    chairman: str | None = None
    venue: str | None = None
    paragraph: int | None = None
    statutes_applied: list[str] = []

    @field_validator(*_LIST_FIELDS, mode="before")
    @classmethod
    def _none_is_empty(cls, value):
        return [] if value is None else value

    @classmethod
    def from_chunk(cls, chunk: dict, section_chunk_ids: list[str], pdf_url: str | None = None) -> "Provision":
        known = {name: chunk[name] for name in cls.model_fields
                 if name in chunk and name not in ("section_chunk_ids", "pdf_url")}
        return cls(**known, section_chunk_ids=section_chunk_ids, pdf_url=pdf_url)
