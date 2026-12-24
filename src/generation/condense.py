"""Follow-up questions: resolve a question that depends on the earlier conversation (2026-11-30).

Plan: docs/plans/2026-11-30-follow-up-questions.md, Section 8.

Since 2026-12-01 (query understanding, plan docs/plans/2026-12-01-query-understanding.md) it
can also run for a first question, when `api.query_understanding` is on: it then corrects the
spelling and normalises everyday wording, and a first question is never UNCLEAR (any failure
searches the user's own text). With the switch off, a first question never comes here.

One model call decides:
    KEEP                  the question stands on its own: the backend uses the user's exact text
    REWRITE: <question>   one standalone question replacing references ("it", "the second one")
    UNCLEAR               it depends on the conversation but what it refers to is not clear:
                          nothing is searched, the user is asked for the full question

Rules on the model's reply, never trusted blindly:
- KEEP uses the user's exact text (decided here, not by comparing the model's echo);
- a reply in any other form is UNCLEAR: a follow-up whose meaning was not established is never
  searched (final review 2026-11-30; it was KEEP before, which could search "Is it paid?" bare);
- a REWRITE that adds a number, or an Act or section, that appears nowhere in what
  the user wrote or in the history sent becomes UNCLEAR (the 2026-10-21 rewrite
  experiment invented both: "Minimum Wages Act 1961").

Previous answers and their source labels are given only so references can be
resolved. They never reach the answer prompt, which still sees only the resolved
question and the retrieved provisions, so an earlier answer can never be cited.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Sequence

from langchain_core.prompts import ChatPromptTemplate

from src.generation.citations import SECTION_MENTION, STATUTE_MENTION
from src.generation.llm import invoke_with_retry

MAX_REWRITE_CHARS = 300

RESOLVE_RULES = """You help a Malaysian employment-law search tool understand the user's latest question. The search works best on clear, standard English that uses the words of employment law.

Reply with exactly one line, in one of these four forms:
KEEP
REWRITE: <the latest question as one standalone question in clear English>
CLARIFY: <question 1> | <question 2>
UNCLEAR

Rules:
0. First check for two meanings. CLARIFY when a word in the latest question gives two materially different legal questions and nothing in the question or the earlier conversation decides between them (verbs such as cut, stop, take or change applied to pay, hours or leave often do this: "can my boss stop my pay" can mean withholding wages already earned, or suspension without pay). Write each meaning as one full question in the words of employment law. In employment law, "cut" or "potong" applied to pay is either a deduction from wages (for something: lateness, uniforms, damage, advances) or a reduction of the wage rate (lower pay from now on); when neither the question nor the earlier conversation says which, CLARIFY. If the user already chose one meaning (for example by asking one of the options an earlier clarification offered), that decides it: REWRITE with that meaning and do not ask again. Never choose a meaning the user has not chosen. Do not use CLARIFY for a question that is merely short or general.
1. KEEP only if the latest question is already clear English that uses the words of employment law, has no misspellings, abbreviations or informal words, and can be understood on its own. KEEP also when it is on a different topic from the earlier turns: then nothing in the earlier turns can complete it.
2. REWRITE when the wording needs normalising: correct the spelling and grammar; write out abbreviations (MC means a medical certificate, that is sick leave; OT means overtime); use the plain words of employment law for everyday words, even when it is spelled correctly (boss: employer; salary or pay: wages; fired or sacked: dismissed; quit: resign; maid: domestic servant); leave out filler such as "lah", "ah" or "can or not". Keep the short name of an Act as the user wrote it (for example "EA" or "IRA").
3. REWRITE also when the latest question clearly continues the earlier conversation ("it", "that", "the second one", "what if ...", "and in my case?", "and on a public holiday?"). Replace only those references with what they refer to. In such a continuing question, a word whose meaning the user already chose keeps that meaning, in the words of the chosen question, unless the latest question clearly changes it. Words such as "this amendment", "this Act" or "this" in a question about a different topic do not refer to the earlier turns: do not resolve them. Never add the name of an Act, Order or Ordinance from an earlier turn to a question about a different topic.
4. Keep every fact the user stated, with the same meaning: every number, date, period, amount, person, condition and negation. Keep the user's point of view ("I", "my employer"). Do not narrow or widen the question.
5. If the latest question states something that differs from earlier turns, the latest question wins.
6. Earlier answers and their sources are shown only so that you can tell what the user refers to. They are not a legal source: do not add their legal content, conclusions or numbers unless the latest question refers to them.
7. Do not answer the question. Do not add facts, numbers, Acts or sections that the user did not state or refer to. Do not translate a question written in Malay; common Malaysian English words inside an English question may be normalised.
8. UNCLEAR only if the latest question depends on the earlier conversation but you cannot tell what it refers to."""

RESOLVE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", RESOLVE_RULES), ("human", "{conversation}\n\nLatest question: {question}")])

# Kept from the 2026-10-21 rewrite experiment (moved here from src/evaluation/rewrite.py).
LABEL = re.compile(r"^(?:rewritten|formal|rephrased)?\s*(?:question|query)\s*:\s*", re.IGNORECASE)
UNITS = "one|two|three|four|five|six|seven|eight|nine"
TEENS = "ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
NUMBER = re.compile(rf"\b(?:\d+(?:\.\d+)?|(?:{TENS})(?:-(?:{UNITS}))?|{TEENS}|{UNITS}|hundred|thousand)\b", re.IGNORECASE)


def clean_rewrite(text: str) -> str:
    """The rewritten sentence alone: first non-empty line, no label, no surrounding quotes."""
    for line in text.splitlines():
        line = LABEL.sub("", line.strip()).strip().strip("\"'“”").strip()
        if line:
            return line
    raise ValueError("empty rewrite")


WORD_VALUES = {w: str(n) for n, w in enumerate(f"zero|{UNITS}|{TEENS}".split("|"))} | {
    w: str(10 * n) for n, w in enumerate(TENS.split("|"), start=2)}


def _value(number: str) -> str:
    """"7", "seven" and "Seven" are one fact; "twenty-one" is 21."""
    parts = number.lower().split("-")
    if all(p in WORD_VALUES for p in parts):
        return str(sum(int(WORD_VALUES[p]) for p in parts))
    return number.lower()


def added_numbers(original: str, rewrite: str) -> list[str]:
    """Numbers (digits or words) in the rewrite that the original does not contain."""
    present = {_value(n) for n in NUMBER.findall(original)}
    return list(dict.fromkeys(n for n in NUMBER.findall(rewrite) if _value(n) not in present))


@dataclass(frozen=True)
class Turn:
    """One earlier turn, as the browser sends it (src/api/schema.py HistoryTurn has the same fields)."""
    question: str
    answer: str | None = None
    citations: Sequence[str] = field(default_factory=tuple)


@dataclass(frozen=True)
class Resolution:
    decision: Literal["keep", "rewrite", "unclear", "clarify"]
    query: str  # what is searched: the user's exact text for keep, unclear and clarify
    options: tuple[str, ...] = ()  # clarify: the two meanings offered to the user (never searched on a guess)
    translation: str | None = None  # the checked English text of a question the language gate stopped (translate.py)


def format_history(turns: Sequence[Turn]) -> str:
    if not turns:
        return "No earlier conversation."
    lines = ["Earlier conversation, oldest first:"]
    for n, turn in enumerate(turns, start=1):
        lines.append(f"Turn {n} question: {turn.question}")
        if turn.answer:
            lines.append(f"Turn {n} answer (for reference only, not a legal source): {turn.answer}")
        if turn.citations:
            lines.append(f"Turn {n} sources: " + "; ".join(turn.citations))
    return "\n".join(lines)


def _unsupported(rewrite: str, question: str, turns: Sequence[Turn]) -> list[str]:
    """Numbers, Acts or sections in the rewrite that nothing in the conversation mentions."""
    seen = " ".join([question] + [t.question for t in turns] + [t.answer or "" for t in turns]
                    + [c for t in turns for c in t.citations])
    names = " ".join([question] + [t.question for t in turns] + [c for t in turns for c in t.citations]).lower()
    mentions = [m.group() for pattern in (SECTION_MENTION, STATUTE_MENTION) for m in pattern.finditer(rewrite)]
    # A number the user wrote is a fact: it must survive. "one" is skipped ("the second one" is a pronoun).
    # shortcut: "one month" rewritten to "a month" is accepted; upgrade if that ever loses a fact.
    dropped = [n for n in added_numbers(rewrite, question) if n.lower() != "one"]
    return added_numbers(seen, rewrite) + dropped + [m for m in mentions if " ".join(m.lower().split()) not in names]


def parse_resolution(text: str, question: str, turns: Sequence[Turn]) -> Resolution:
    """The decision from the model's reply; the checks above decide whether a rewrite is used.

    Anything not usable falls back: a follow-up to UNCLEAR (never searched on a guess), a first
    question (no history: nothing to be unclear about) to the user's own text (plan 2026-12-01)."""
    fallback = Resolution("unclear" if turns else "keep", question)
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if re.fullmatch(r"UNCLEAR\W*", first, re.IGNORECASE):
        return fallback
    if re.fullmatch(r"KEEP\W*", first, re.IGNORECASE):
        return Resolution("keep", question)
    return _rewrite_or_clarify(first, question, turns) or fallback


def _checked(text: str, question: str, turns: Sequence[Turn]) -> str | None:
    """One rewritten question that passes every check, or None."""
    try:
        rewrite = clean_rewrite(text)
    except ValueError:
        return None
    # Twice the question, never below 300: a faithful rewrite of a long question must fit (bug fix 2026-12-01).
    if len(rewrite) > max(MAX_REWRITE_CHARS, 2 * len(question)) or _unsupported(rewrite, question, turns):
        return None
    return rewrite


def _rewrite_or_clarify(first: str, question: str, turns: Sequence[Turn]) -> Resolution | None:
    """REWRITE: <q> or CLARIFY: <q1> | <q2>, checked; None for anything else (the caller falls back)."""
    if match := re.match(r"REWRITE\s*:\s*(.*)", first, re.IGNORECASE):
        rewrite = _checked(match.group(1), question, turns)
        return Resolution("rewrite", rewrite) if rewrite else None
    if match := re.match(r"CLARIFY\s*:\s*(.*)", first, re.IGNORECASE):
        options = [_checked(part, question, turns) for part in match.group(1).split("|")[:2]]
        if len(options) == 2 and all(options) and options[0] != options[1]:
            return Resolution("clarify", question, tuple(options))
    return None  # an unreadable reply: never guessed


def resolve(chain, question: str, turns: Sequence[Turn], retries: int = 3) -> Resolution:
    """One call through RESOLVE_PROMPT | model, then parse_resolution."""
    reply = invoke_with_retry(chain, {"conversation": format_history(turns), "question": question}, retries=retries)
    return parse_resolution(reply.text, question, turns)
