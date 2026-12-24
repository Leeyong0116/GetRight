"""The text a ranking stage reads for one chunk: citation, section title, then content.

BM25 indexes it (src/indexing/bm25.py, as `index_text`) and the reranker scores it
(src/retrieval/rerank.py, as `passage`). One function in a module of its own, so the two
stages always read the same text and neither module depends on the other.

The citation is in the text so that a question naming "section 60E" matches (measured
2026-10-10, plan docs/plans/2026-10-10-m3-retrieval.md, Section 3). This is not what is
embedded: the dense side embeds `content` only, as the CP1 chunk schema fixes.
"""

from __future__ import annotations


def labelled_text(chunk: dict, body: str | None = None) -> str:
    """Citation, section title, then `body` (the chunk's content by default); empty parts left out."""
    text = chunk["content"] if body is None else body
    return " ".join(part for part in (chunk["citation"], chunk.get("section_title"), text) if part)
