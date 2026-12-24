"""Demonstration-copy check for the two-shot prompt (evaluation only, plan 2026-12-02).

A run of 8 or more words that appears both in a demonstration answer and in a real answer is
reported as a WARNING for manual reading: legal terms can overlap by chance, but text copied
from a demonstration (often with its marker) would be a wrong, valid-looking citation.
Markers, case and punctuation are ignored. Nothing here changes an answer.
"""

from __future__ import annotations

import re

MIN_WORDS = 8


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", re.sub(r"\[\d+\]", " ", text.lower()))


def demonstration_copies(answer: str | None, demonstrations: list[str], n: int = MIN_WORDS) -> list[str]:
    """Each maximal run of n+ answer words that also appears in a demonstration, in answer order."""
    words = _words(answer or "")
    shared = {tuple(d[i:i + n]) for d in map(_words, demonstrations) for i in range(len(d) - n + 1)}
    hits = [i for i in range(len(words) - n + 1) if tuple(words[i:i + n]) in shared]
    runs: list[list[int]] = []
    for i in hits:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i   # overlapping windows extend one copied run
        else:
            runs.append([i, i])
    return [" ".join(words[start:end + n]) for start, end in runs]
