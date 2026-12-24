"""Markers in the answer -> citations from chunk metadata (M4).

The model writes [n] after a statement, where n is a context block. Here
each n is looked up in the blocks, the markers are renumbered in order of
first use, and the citation is copied from that block's metadata. A number
with no block is removed from the text and recorded, never guessed.

The checks below measure traceability (is each statement tied to a source
the model was shown?), not legal correctness (CLAUDE.md, core contribution 2).
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from src.generation.schema import Citation
from src.retrieval.schema import RetrievedChunk

MARKER = re.compile(r"(\s*)\[\s*(\d+(?:\s*[-–,]\s*\d+)*)\s*\]")
MAX_RANGE = 20
MIN_SENTENCE_WORDS = 6
# Sentence ends: whitespace after . ! ? or a closing marker, before a capital, quote or bracket.
SENTENCE_BREAK = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z\"'(])")
SECTION_MENTION = re.compile(
    r"\b(?:sections?|subsections?|regulations?|reg\.|ss?\.)\s?\d+[A-Z]*(?:\(\w+\))*", re.IGNORECASE)
# Case wording that keeps an award to its own case (prompt rule 9): "in one case", "the same case",
# "one Industrial Court decision", "in Industrial Court cases", "the court held", "that award".
CASE_WORDING = re.compile(
    r"\b(?:(?:one|a|an|that|this|the same|another|these|those)\s+(?:industrial court\s+)?(?:case|award|decision)s?"
    r"|industrial court (?:case|award|decision)s?"
    r"|court (?:held|found|decided|said|stated|ruled|noted|observed|accepted|considered|explained|applied|described)"
    r"|the award)\b", re.IGNORECASE)
# A markdown table separator row ("|---|:---:|"); same rule as the frontend (answerText.ts).
TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")
STATUTE_MENTION = re.compile(r"\b(?:[A-Z][a-z]+ )+(?:Act|Ordinance)\b(?: \d{4})?|\b(?:EA|IRA)\b(?: \d{4})?|\bCap\. ?\d+")


class Resolved(BaseModel):
    answer: str
    citations: list[Citation]
    invalid_markers: list[int]
    uncited_sentences: int
    provision_mentions: list[str]


def _numbers(group: str) -> list[int]:
    numbers: list[int] = []
    for part in group.split(","):
        ends = [int(x) for x in re.split(r"\s*[-–]\s*", part.strip())]
        low, high = min(ends), max(ends)
        numbers += list(range(low, high + 1)) if high - low <= MAX_RANGE else ends
    return list(dict.fromkeys(numbers))


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in re.sub(r"^\||\|$", "", line).split("|")]


def _uncited_sentences(text: str) -> int:
    """Sentences of 6+ words without a marker, plus unmarked table value cells.

    A table is a "|" header row followed by a separator row, as the frontend reads it. The header
    and separator are not claims. In each data row the first cell is the row label; every other
    cell that states something (a letter or digit) must carry its own marker, so each unmarked
    value cell counts as one uncited claim (the author's rule, plan 2026-12-02: per cell, not per row)."""
    count = 0
    lines = [line.strip() for line in text.splitlines()]
    width = 0   # header width while inside a table, else 0
    for i, line in enumerate(lines):
        if not width and line.startswith("|") and i + 1 < len(lines) and TABLE_SEPARATOR.match(lines[i + 1]):
            width = len(_cells(line))
            continue
        if width and line.startswith("|"):
            if not TABLE_SEPARATOR.match(line):
                count += sum(1 for cell in _cells(line)[1:width]
                             if re.search(r"[A-Za-z0-9]", cell) and not MARKER.search(cell))
            continue
        width = 0
        for sentence in SENTENCE_BREAK.split(line):
            if not sentence or sentence.endswith(":") or MARKER.search(sentence):
                continue
            if len(re.findall(r"[A-Za-z]+", sentence)) >= MIN_SENTENCE_WORDS:
                count += 1
    return count


def _mentions(text: str) -> list[str]:
    found = [(m.start(), m.group()) for pattern in (SECTION_MENTION, STATUTE_MENTION) for m in pattern.finditer(text)]
    cleaned = (re.sub(r"^(?:The|Under|In|By) ", "", mention) for _, mention in sorted(found))
    return list(dict.fromkeys(cleaned))


def award_rule_sentences(answer: str, citations: list[Citation]) -> int:
    """Sentences citing an award with no case wording: an award stated as a general rule (rule 9).

    Runs on the renumbered answer. Evaluation only: it counts the risk and changes nothing."""
    awards = {c.number for c in citations if c.doc_type == "award"}
    if not awards:
        return 0
    count = 0
    for line in answer.splitlines():
        for sentence in SENTENCE_BREAK.split(line.strip()):
            cited = {n for m in MARKER.finditer(sentence) for n in _numbers(m.group(2))}
            if cited & awards and not CASE_WORDING.search(sentence):
                count += 1
    return count


def resolve(text: str, blocks: list[RetrievedChunk]) -> Resolved:
    """Renumber markers by first use and build citations from the blocks they name."""
    assigned: dict[int, int] = {}   # block number -> citation number
    invalid: list[int] = []

    def rewrite(match: re.Match) -> str:
        kept = []
        for n in _numbers(match.group(2)):
            if 1 <= n <= len(blocks):
                kept.append(assigned.setdefault(n, len(assigned) + 1))
            elif n not in invalid:
                invalid.append(n)
        if not kept:
            return ""
        return match.group(1) + "".join(f"[{c}]" for c in dict.fromkeys(kept))

    answer = MARKER.sub(rewrite, text).strip()
    citations = [Citation.from_chunk(number, blocks[block - 1]) for block, number in assigned.items()]
    return Resolved(answer=answer, citations=citations, invalid_markers=invalid,
                    uncited_sentences=_uncited_sentences(answer), provision_mentions=_mentions(answer))
