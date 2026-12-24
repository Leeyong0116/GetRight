"""The official PDF behind each chunk, and the PDF page to open it at (plan 2026-12-08).

The source panel links to the PDF the chunk was parsed from, served by the API, at the page
that holds the provision, so a reader can check the citation against the source document.

Chunks store the page number printed on the page (`source_page`), not its position in the PDF.
The two differ (covers, arrangement of sections), so the printed number is mapped back to the
PDF page with the same extraction the parser used. Awards and documents numbered by PDF page
(`page_numbers: pdf_index`) already store the PDF page.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Callable, Iterable


def page_map(pages: Iterable, start: int = 0) -> dict[int, int]:
    """Printed page number -> 1-based PDF page; the first page that prints it, from `start` on."""
    out: dict[int, int] = {}
    for page in pages:
        if page.index >= start and page.printed_page is not None:
            out.setdefault(page.printed_page, page.index + 1)
    return out


def _extract(doc: dict, raw_dir: str):
    from src.ingestion.extract import extract_document  # PyMuPDF, loaded only when a link is built

    return extract_document(doc, raw_dir)


class SourcePdfs:
    def __init__(self, config: dict, extract: Callable = _extract):
        corpus, awards = config.get("corpus", {}), config.get("awards", {})
        self._docs = {doc["id"]: doc for doc in corpus.get("documents", [])}
        self._raw_dir = corpus.get("raw_dir", "")
        self._files = {doc_id: Path(self._raw_dir) / doc["file"] for doc_id, doc in self._docs.items()}
        for award in awards.get("documents", []):  # doc_id as src/ingestion/awards.py builds it
            number, year = re.match(r"(\d+) of (\d{4})", award["award_number"]).groups()
            self._files[f"ICA{year}_{number}"] = Path(awards["raw_dir"]) / award["file"]
        self._extract = extract
        self._maps: dict[str, dict[int, int]] = {}
        self._lock = threading.Lock()

    def path(self, doc_id: str) -> Path | None:
        """The PDF of a registered document, if it is on disk. Unregistered ids never reach the disk."""
        path = self._files.get(doc_id)
        return path if path is not None and path.is_file() else None

    def page(self, chunk: dict) -> int | None:
        """The 1-based PDF page that holds the chunk's printed page, or None."""
        printed, doc_id = chunk.get("source_page"), chunk.get("doc_id")
        if printed is None or doc_id not in self._files:
            return None
        doc = self._docs.get(doc_id)
        if doc is None or doc.get("page_numbers") == "pdf_index":  # awards: always the PDF page
            return printed
        with self._lock:  # each document is extracted once (under a second each)
            if doc_id not in self._maps:
                self._maps[doc_id] = page_map(self._extract(doc, self._raw_dir), doc.get("body_start_page", 0))
        return self._maps[doc_id].get(printed)

    def url(self, chunk: dict) -> str | None:
        doc_id = chunk.get("doc_id")
        if doc_id is None or self.path(doc_id) is None:
            return None
        page = self.page(chunk)
        return f"/api/documents/{doc_id}/pdf" + (f"#page={page}" if page else "")
