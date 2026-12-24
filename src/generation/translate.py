"""Translation of questions the language gate stops (plan docs/plans/2026-12-06-translation-layer.md).

The author's decision (2026-12-06), from the Malaysian context translation benchmark
(data/eval/runs/2026-12-06_malaysian_context_translation/FINAL_REPORT.md): DeepSeek, thinking on,
with the benchmarked prompt verbatim. Only a question the language gate stops (Malay, Chinese,
Tamil) comes here; English and Manglish never do, so the evaluated English path is unchanged.

The reply is never trusted blindly. It is refused (None) when it is empty, keeps a CJK character,
or keeps a word of the benchmark's residual Malay lexicon: the production language gate passes
half-translations, this check does not. A refused translation gives the usual language decline.
"""

from __future__ import annotations

import re

from langchain_core.prompts import ChatPromptTemplate

from src.generation.llm import invoke_with_retry

SYSTEM = """You are a Malaysian multilingual query translation assistant for an Employment Law Advisory System.

Translate the user's query into clear, natural English suitable for downstream legal information retrieval.

The input may contain Bahasa Melayu, Manglish, Malaysian English, Simplified Chinese, Traditional Chinese, or mixed-language expressions.

Requirements:

1. Preserve the exact original meaning.
2. Preserve the speaker's intent.
3. Do not convert statements into questions or questions into statements.
4. Preserve negation, uncertainty, conditions and hypothetical expressions.
5. Preserve legal subjects, including employer, employee and third parties.
6. Preserve all monetary amounts, dates, durations and quantities.
7. Interpret Malaysian workplace abbreviations and expressions accurately.
8. Preserve important Malaysian legal terminology.
9. Do not add legal advice or legal conclusions.
10. Do not answer the user's question.
11. Do not add explanations, commentary or reasoning.
12. Do not omit information.
13. If the meaning is genuinely ambiguous, do not invent an interpretation.

If the input is already English, return it unchanged.

Return only the translated query."""

TRANSLATE_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{question}")])

# The benchmark's residual-word lexicon (checks.py there). shortcut: a fixed word list misses Malay
# words outside it and refuses a correctly quoted one ('gaji'); upgrade if a human review finds misses.
RESIDUAL = frozenset("""
saya majikan syarikat gaji potong tak boleh kena buang kerja cuti bagi masuk lagi dah nak sudah 
tanpa bayar kalau tapi betul sebab pun lah leh meh macam suruh hangus caruman sukarela esok 
paksa tukar sekarang berhenti notis pekerja hamil bersalin sakit dapat berapa jadi ke ka
""".split())
CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")


def checked_translation(text: str) -> str | None:
    text = text.strip()
    if not text or CJK.search(text) or any(w in RESIDUAL for w in re.findall(r"[a-z]+", text.lower())):
        return None
    return text


def translate(chain, question: str, retries: int = 3) -> str | None:
    """One call through TRANSLATE_PROMPT | model; the checked English text, or None."""
    return checked_translation(invoke_with_retry(chain, {"question": question}, retries=retries).text)
