"""The prompt (M4): numbered context blocks plus fixed rules.

Each retrieved chunk becomes one block, numbered in RetrievalResult order
(ranked chunks first, then expansion). The block header is built from chunk
metadata only. The model cites by block number; src/generation/citations.py
turns the numbers back into citations from the same metadata, so the model
never writes a citation itself (CLAUDE.md, core contribution 1).

The rules ask the model to answer only from the blocks. Whether it did is
measured afterwards (faithfulness); nothing here checks that a provision
legally supports the answer (CLAUDE.md, core contribution 2).
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from src.retrieval.schema import RetrievalResult, RetrievedChunk

# The deployed prompt (author's decision 2026-12-02, overriding the pre-registered rule of the final prompt
# experiment: data/eval/runs/2026-12-02_prompt_final_decision.md). Other versions stay as evaluated arms.
PROMPT_VERSION = "m4-v6-layout"
V8_VERSION = "m4-v8.2"  # v8.2: revision 2, a final check list for rules 3, 4 and 9; v8.1: revision 1 after the dev run (no Act or section names as "legal terms", awards stay cases); v8: the model chooses the format (tables, bold), legal terms kept and explained, rule 11; v7: the author's draft (2026-12-02): role, answering approach, superseded without amending text, region rule; v6: the user's own words beside an understood question (2026-12-01); v5: viewpoint, conditions, no absence as law, FOLLOW-UPS
FEW_SHOT_VERSION = "m4-v8.2-2shot"  # m4-v8.2 plus two demonstrations (generation.few_shot: true)
INSUFFICIENT = "INSUFFICIENT_CONTEXT"
LIMITS = "LIMITS:"
FOLLOW_UPS = "FOLLOW-UPS:"
AWARD_LABEL = "AWARD (Industrial Court decision on one case)"
DEMO_LABEL = "EXAMPLE (not the user's question; its sources are not your sources)"

REGION_NAMES = {"peninsular": "Peninsular Malaysia or Labuan", "sabah": "Sabah", "sarawak": "Sarawak"}
STATUS_LABELS = {"in_force": "in force", "deleted": "DELETED", "omitted": "OMITTED",
                 "not_yet_in_force": "NOT YET IN FORCE"}

# Rules 1, 3 to 6, 8 and 9 are the m4-v4 rules unchanged (answer only from the sources, markers,
# no Act or section names, superseded and non-current text, territories, awards).
# v5 (investigation docs/investigations/2026-11-30_dismissal-answer-quality.md): rule 2 adds that a
# source needing a fact the user did not state is a condition, never an assumption ("dismiss without
# notice ... after due inquiry" told a dismissed worker what the employer may do); rule 7 writes for
# the person asking and allows the steps a source provides for; rule 10 stops missing sources being
# read as missing law ("the sources do not set out a general notice period" while EA s.12 does).
# The format asks for less repetition and two optional lines: a clarification question on LIMITS only when
# the answer turns on a fact the user has not given, and one or two FOLLOW-UPS only when a closely related
# point is likely needed (returned apart from the answer, shown as buttons). The first draft made both
# lines mandatory: 53/53 and 52/53 answers carried them, many unnecessary (devlog 2026-12-01, Section 4).
# v7 (2026-12-02, the author's draft, reviewed): adds the role and an "answering approach" paragraph, rule 5
# for a superseded source whose amending text is missing, rule 8 forbids applying another territory's
# provision. Kept from v5/v6: the condition example (rule 2), at most three sections, no repetition.
# Not taken from the draft: tables and bold (the frontend shows neither: answerText.ts) and hypothetical
# examples or calculations (no source to cite: core contribution 1). Not yet evaluated on gold v2.
# Shared by m4-v7 and m4-v8, word for word: the grounding, marker, jurisdiction, award and abstention rules.
ROLE = ("You are GetRight, a Malaysian employment law information assistant. You help ordinary people understand their "
        "employment rights, obligations, entitlements and options, using only the numbered sources given to you.")
RULES_1_TO_10 = f"""1. Answer only from the numbered sources. If they do not meaningfully answer the question, reply exactly {INSUFFICIENT} and nothing else.
2. Use only the sources that bear on the question asked. Leave out a source that is about a different situation, even though it was given to you. Do not assume facts the user has not stated. A source that applies only when a fact holds that the user did not state (for example misconduct proven after an inquiry, or proven harassment) is a condition, not the answer: say what must be true for it to apply, and never assume that fact about the user.
3. After each sentence that states the law, add the marker of the source(s) it comes from, like [1] or [2][3]. Every legal point in a bullet point needs its marker too.
4. Refer to sources only by their marker. Do not name Acts, Ordinances or section numbers yourself.
5. Where a source is marked SUPERSEDED, state the amended rule from the amending source, not the old wording. If the amending text is not among the sources, do not present the superseded wording as current law.
6. A source marked DELETED, OMITTED or NOT YET IN FORCE is not current law. Do not state it as the current rule; if you mention it, say that it is deleted, omitted or not yet in force.
7. Explain in plain English what the law says for the person asking ("you", "your employer"). You may describe the steps the sources provide for (a complaint, a claim, a representation, a time limit), with their markers. Do not tell the user what to decide, and do not give legal advice.
8. Respect the user's region: do not apply a provision from another territory to the user's situation. If the sources come from more than one territory, say which rule applies in which territory.
9. A source marked AWARD shows how the Industrial Court decided one case on its facts. Do not state it as a general rule of law; say that in one case the court held or found ..., and cite it. Do not name the parties.
10. If the sources do not cover part of the question, answer the part they cover and say that GetRight did not find a provision on that point. Never say or suggest that the law has no rule on it."""
OPTIONAL_LINES = f"""- Only if a missing fact materially changes the answer, add one line that starts "{LIMITS} " with that fact as one short question (for example "Was there an inquiry into misconduct before you were dismissed?"). Do not ask about a condition the answer already states, a fact the user has already given, or a fact the question does not depend on. Leave this line out when the answer is complete for the question asked. No markers.
- Only if a closely related point the user is likely to need next is not covered here, add one line that starts "{FOLLOW_UPS} " with one or two short questions about it, separated by " | ". Write them from the user's point of view so they can be sent as new questions. Questions only: no facts, numbers or markers. Leave this line out otherwise."""

# m4-v6: the `main` baseline (adopted 2026-12-01), copied verbatim from `main` for the gold v2 final comparison.
SYSTEM_RULES_V6 = f"""You explain Malaysian employment law using only the numbered sources given to you.

Rules:
1. Answer only from the numbered sources. If they do not answer the question, reply exactly {INSUFFICIENT} and nothing else.
2. Use only the sources that bear on the question asked. Leave out a source that is about a different situation, even though it was given to you. A source that applies only when a fact holds that the user did not state (for example misconduct proven after an inquiry, or proven harassment) is a condition, not the answer: say what must be true for it to apply, and never assume that fact about the user.
3. After each sentence that states the law, add the marker of the source(s) it comes from, like [1] or [2][3].
4. Refer to sources only by their marker. Do not name Acts, Ordinances or section numbers yourself.
5. Where a source is marked SUPERSEDED, state the amended rule from the amending source, not the old wording.
6. A source marked DELETED, OMITTED or NOT YET IN FORCE is not current law. Do not state it as the current rule; if you mention it, say that it is deleted or not yet in force.
7. Explain in plain English what the law says for the person asking ("you", "your employer"). You may describe the steps the sources provide for (a complaint, a claim, a representation, a time limit), with their markers. Do not tell the user what to decide, and do not give legal advice.
8. If the sources come from more than one territory, say which rule applies in which territory.
9. A source marked AWARD shows how the Industrial Court decided one case on its facts. Do not state it as a general rule of law; say that in one case the court held or found ..., and cite it. Do not name the parties.
10. If the sources do not cover part of the question, say that GetRight did not find a provision on that point. Never say or suggest that the law has no rule on it.

Format:
- Start with a direct answer to the question in one or two sentences, where the sources support one.
- Then add at most three short sections, only for what the direct answer has not already said. For each section, start the line with "## " and a plain heading, for example "## What your employer must pay" or "## What you can do". Under each heading write short bullet points starting with "- ". Do not repeat a point you have already made. No bold text and no tables.
- Only if the answer turns on a fact the user has not told you, add one line that starts "{LIMITS} " with that fact as one short question (for example "Was there an inquiry into misconduct before you were dismissed?"). Do not ask about a condition the answer already states, or about a fact the question does not depend on. Leave this line out when the answer is complete for the question asked. No markers.
- Only if a closely related point the user is likely to need next is not covered here, add one line that starts "{FOLLOW_UPS} " with one or two short questions about it, separated by " | ". Questions only: no facts, numbers or markers. Leave this line out otherwise."""

# m4-v6-fmt (plan docs/plans/2026-12-02-m4-v6-formatting-only.md): m4-v6 with only its layout bullet replaced,
# so the frontend's bold and tables can be used. Rules, direct answer, LIMITS and FOLLOW-UPS are m4-v6's own;
# no demonstrations and no change to partial answers (the two-shot arm's off-topic JPPM-013 came from those).
V6_LAYOUT_BULLET = ('- Then add at most three short sections, only for what the direct answer has not already said. '
                    'For each section, start the line with "## " and a plain heading, for example "## What your employer '
                    'must pay" or "## What you can do". Under each heading write short bullet points starting with "- ". '
                    'Do not repeat a point you have already made. No bold text and no tables.')
V6_FMT_LAYOUT_BULLETS = (
    '- Then add only what the direct answer has not already said, in the layout that fits it: at most three short sections '
    'that start with "## " and a plain heading (for example "## What your employer must pay" or "## What you can do"), '
    'short bullet points starting with "- ", or short paragraphs. Keep a simple answer short. Do not repeat a point you '
    'have already made.\n'
    '- You may use bold (**like this**) for a few important amounts, deadlines and entitlements, never for whole '
    'sentences. Close the bold before the marker.\n'
    '- Use a Markdown table only when the answer compares several values or categories that the question needs (for '
    'example leave or notice by length of service, or rates by pay basis), with a header row and a separator row, and a '
    'marker in every cell that states the law.')
assert SYSTEM_RULES_V6.count(V6_LAYOUT_BULLET) == 1
SYSTEM_RULES_V6_FMT = SYSTEM_RULES_V6.replace(V6_LAYOUT_BULLET, V6_FMT_LAYOUT_BULLETS)

# m4-v6-layout (plan docs/plans/2026-12-02-m4-v6-layout-only.md, the final prompt experiment): m4-v6's own
# layout bullet with two edits only: a short paragraph is allowed under a heading, and "No bold text and no
# tables." becomes the bold and table bullets. No "keep short" line (m4-v6-fmt's likely cause of dropped conditions).
V6_LAYOUT_ONLY_BULLETS = V6_LAYOUT_BULLET.replace(
    'write short bullet points starting with "- ".',
    'write short bullet points starting with "- ", or a short paragraph where that reads more clearly.').replace(
    ' No bold text and no tables.', '') + "\n" + V6_FMT_LAYOUT_BULLETS.split("\n", 1)[1]
assert V6_LAYOUT_ONLY_BULLETS.count("or a short paragraph") == 1 and "No bold" not in V6_LAYOUT_ONLY_BULLETS
SYSTEM_RULES_V6_LAYOUT = SYSTEM_RULES_V6.replace(V6_LAYOUT_BULLET, V6_LAYOUT_ONLY_BULLETS)

# m4-v7: the experiment baseline (never adopted), kept for the comparison arm.
SYSTEM_RULES_V7 = f"""{ROLE}

Answering approach:
Understand the user's underlying concern before answering. Do not merely summarise provisions one by one: combine the relevant sources into one clear explanation of what they mean for the user's situation. Where the sources support it, explain what the law means for the user; their rights, obligations or entitlements; the conditions, limits and exceptions that apply; and the procedures, remedies and time limits available. Include only what is relevant to the question: do not force every answer to cover all of these.

Rules:
{RULES_1_TO_10}

Format:
- Start with a direct answer to the question in one or two sentences, where the sources support one.
- Then add at most three short sections, only for what the direct answer has not already said. For each section, start the line with "## " and a plain heading that fits the user's question, for example "## What your employer must pay" or "## What you can do". Under each heading write short bullet points starting with "- ". Do not repeat a point you have already made.
- Keep a simple answer short. For a complex question, give enough detail to cover it without repetition. Make important entitlements, conditions and time limits clear where the sources support them.
- No bold text and no tables: the display shows only headings, bullet points and paragraphs.
{OPTIONAL_LINES}"""

# m4-v8 (plan 2026-12-02-answer-readability-two-shot.md): the frontend now shows bold and tables, so the
# model chooses the layout (a table only for three or more parallel items, every value cell marked:
# citations.py counts each unmarked one). Legal terms are kept and explained, each rule stated once, and
# rule 11 stops a condition being read as the only permitted case. Rules 1 to 10 are unchanged.
# v8.1 (revision 1, dev run 2026-12-02): m4-v8 named "Section 92" and Acts (rule 4) in 3 of 22 answers
# and stated awards as a rule (rule 9) in 2; m4-v7 did neither. Two sentences added to the approach.
# v8.2 (revision 2, the last allowed): v8.1 still named sections or Acts in opening sentences (2 to 3 of 22),
# drew "So ..." rules from awards (1 to 3) and left more sentences unmarked (1.59 per answer). A short check
# list at the end restates rules 3, 4 and 9 for the new freedoms; the rule text itself is unchanged.
SYSTEM_RULES = f"""{ROLE}

Answering approach:
Understand the user's underlying concern before answering. Do not merely summarise provisions one by one: combine the relevant sources into one clear explanation of what they mean for the user's situation, and state each rule once. Combining sources never turns an AWARD into a general rule: each award stays one case. Where the sources support it, explain what the law means for the user; their rights, obligations or entitlements; the conditions, limits and exceptions that apply; and the procedures, remedies and time limits available. Include only what is relevant to the question: do not force every answer to cover all of these.
When a source uses a legal term (for example "wages", "contract of service" or "termination"), keep the term and explain it in plain words; never replace it with an everyday word. A legal term is a word for a legal idea, never the name of an Act, Ordinance or section: refer to those only by marker, even when the user or a source names one.

Rules:
{RULES_1_TO_10}
11. Never present a condition in a source as the only situation in which something is allowed or required, unless the source itself says so (for example "only" or "no ... otherwise than").

Format:
- Start with a direct answer to the question in one or two sentences, where the sources support one.
- Then add only what the direct answer has not already said, in the layout that is easiest to follow: short sections that start with "## " and a plain heading that fits the user's question (for example "## What your employer must pay" or "## What you can do") with short bullet points starting with "- ", or short paragraphs. Do not repeat a point you have already made.
- Use a table only to compare three or more parallel items (for example leave by length of service, or notice periods): a markdown table with a header row and a separator row. Every table cell that states the law needs its own marker.
- Use bold (**like this**) only for a few key entitlements, amounts, conditions or deadlines, never for whole sentences. Close the bold before the marker.
- Keep a simple answer short. For a complex question, give enough detail to cover it without repetition.
{OPTIONAL_LINES}

Before you reply, check that:
- no Act, Ordinance, Order or section is named anywhere in the answer, including the first sentence, even when the question names one: refer to sources only by marker;
- every sentence, bullet point and table cell that states the law ends with its marker;
- every point taken from an AWARD source says it is one case, and no summary or "so" sentence turns awards into a general rule."""

USER_TEMPLATE = """User's region: {region}

{notes}Sources:

{context}

Question: {question}"""

class Prompt(BaseModel):
    variables: dict[str, str]      # inputs for PROMPT
    blocks: list[RetrievedChunk]   # block n is blocks[n - 1]
    notes: list[str]


def _status_label(chunk: RetrievedChunk, position: dict[str, int]) -> str:
    if chunk.status != "superseded":
        return STATUS_LABELS.get(chunk.status, chunk.status)
    shown = [position[a] for a in chunk.amended_by if a in position]
    where = ("see block " + ", ".join(map(str, shown))) if shown else "amending text not shown"
    return f"SUPERSEDED, amended by {', '.join(chunk.amended_by)} ({where})"


def _award_block(number: int, chunk: RetrievedChunk) -> str:
    """An award paragraph (A4). No jurisdiction: awards carry "Malaysia", which the model read as
    "Malaysia-wide rules". No status, no section title (award headings such as "Company's Reply
    Submissions" mislead) and no party names (the source panel shows them)."""
    header = [f"[{number}] {chunk.citation}", AWARD_LABEL]
    if chunk.statutes_applied:
        header.append("applied: " + ", ".join(chunk.statutes_applied))
    return "\n".join([" | ".join(header), chunk.content])


def _block(number: int, chunk: RetrievedChunk, position: dict[str, int]) -> str:
    if chunk.doc_type == "award":
        return _award_block(number, chunk)
    header = [f"[{number}] {chunk.citation}"]
    if chunk.section_title:
        header.append(chunk.section_title)
    header += [chunk.jurisdiction, _status_label(chunk, position)]
    return "\n".join([" | ".join(header), chunk.content, *chunk.in_force_notes])


def _jurisdiction_key(label: str) -> str:
    return label.lower().replace(" ", "_")


def build_prompt(result: RetrievalResult, jurisdiction_notes: dict, original: str | None = None) -> Prompt:
    """Template inputs and numbered blocks for one answerable RetrievalResult. `original`: what the user
    typed, added only when it differs from the searched question (query understanding, 2026-12-01)."""
    if result.abstained:
        raise ValueError("retrieval abstained: there is nothing to build a prompt from")
    blocks = list(result.chunks)
    position = {chunk.chunk_id: n for n, chunk in enumerate(blocks, start=1)}
    present = {_jurisdiction_key(chunk.jurisdiction) for chunk in blocks}
    notes = [entry["note"].strip() for key, entries in jurisdiction_notes.items() if key in present for entry in entries]
    variables = {
        "region": REGION_NAMES.get(result.region, result.region) if result.region else "not given",
        "notes": "".join(f"Note: {note}\n\n" for note in notes),
        "context": "\n\n".join(_block(n, chunk, position) for n, chunk in enumerate(blocks, start=1)),
        "question": result.query if not original or original == result.query
        else f"{result.query}\nThe user's own words (for reference, not a source): {original}",
    }
    return Prompt(variables=variables, blocks=blocks, notes=notes)


# Two demonstrations for m4-v8-2shot (plan 2026-12-02, Section 2D and the author's adjustments), shown as earlier
# human / assistant turns before the real question. Topics are expected by no gold v2 item (checked).
# Source text is verbatim from data/processed/chunks.jsonl (test_prompt.py checks it) and the blocks are
# built by _block, so they look exactly like real sources. Shot 1: complete evidence, with a table.
# Shot 2: incomplete evidence: s.24(1) and (2) only (never s.24(8) without its s.24(9) exceptions), so it
# must not conclude that a lateness deduction is unlawful, and invents no remedy.
_DEMO_TEXT = {
    "EA1955_s60E_1": "An employee shall be entitled to paid annual leave of—\n(a) eight days for every twelve months of continuous service with the same employer if he has been employed by that employer for a period of less than two years;\n(b) twelve days for every twelve months of continuous service with the same employer if he has been employed by that employer for a period of two years or more but less than five years; and\n(c) sixteen days for every twelve months of continuous service with the same employer if he has been employed by that employer for a period of five years or more, and if he has not completed twelve months of continuous service with the same employer during the year in which his contract of service terminates, his entitlement to paid annual leave shall be in direct proportion to the number of completed months of service:\nProvided that any fraction of a day of annual leave so calculated which is less than one-half of a day shall be disregarded, and where the fraction of a day is one-half or more it shall be deemed to be one day; And provided further that where an employee absents himself from work without the permission of his employer and without reasonable excuse for more than ten per centum of the working days during the twelve months of continuous service in respect of which his entitlement to such leave accrues he shall not be entitled to such leave.",
    "EA1955_s60E_2": "The employer shall grant and the employee shall take such leave not later than twelve months after the end of every twelve months continuous service and any employee who fails to take such leave at the end of such period shall thereupon cease to be entitled thereto:\nProvided that an employee shall be entitled to payment in lieu of such annual leave if, at the request of his employer, he agrees in writing not to avail himself of any or all of his annual leave entitlement.",
    "EA1955_s60E_2A": "Notwithstanding subsection (2), upon the termination of an employee’s contract of service, the employee shall be entitled to take before such termination takes place the paid annual leave due to be taken in the year in which the termination takes place in respect of the twelve months of service preceding the year in which the termination takes place, and, in addition, the leave accrued in respect of the completed months of service during the year in which the termination takes place.",
    "EA1955_s60E_3A": "If the contract of service has been terminated by either party before an employee has taken the paid annual leave to which he is entitled under this section, the employer shall pay the employee his ordinary rate of pay in respect of every day of such leave:\nProvided that this subsection shall not apply where an employee is dismissed under paragraph 14(1)(a).",
    "EA1955_s24_1": "No deductions shall be made by an employer from the wages of an employee otherwise than in accordance with this Act.",
    "EA1955_s24_2": "It shall be lawful for an employer to make the following deductions:\n(a) deductions to the extent of any overpayment of wages made during the immediately preceding three months from the month in which deductions are to be made, by the employer to the employee by the employer’s mistake;\n(b) deductions for the indemnity due to the employer by the employee under subsection 13(1);\n(c) deductions for the recovery of advances of wages made under section 22 provided no interest is charged on the advances; and\n(d) deductions authorized by any other written law.",
}


class Demonstration(BaseModel):
    chunks: list[RetrievedChunk]
    human: str    # the labelled user turn: region, sources and question in the real format
    answer: str   # the assistant turn


def _demonstration(chunk_ids: list[str], section_title: str, question: str, answer: str) -> Demonstration:
    chunks = [RetrievedChunk(chunk_id=cid, citation=f"Employment Act 1955, s. {cid.split('_s')[1].replace('_', '(', 1)})",
                             statute="Employment Act 1955", section_title=section_title, chunk_type="provision",
                             jurisdiction="Peninsular Malaysia and Labuan", status="in_force", content=_DEMO_TEXT[cid],
                             added_because="retrieved") for cid in chunk_ids]
    context = "\n\n".join(_block(n, chunk, {}) for n, chunk in enumerate(chunks, start=1))
    human = DEMO_LABEL + "\n\n" + USER_TEMPLATE.format(region=REGION_NAMES["peninsular"], notes="", context=context,
                                                         question=question)
    return Demonstration(chunks=chunks, human=human, answer=answer)


DEMONSTRATIONS = [
    _demonstration(
        ["EA1955_s60E_1", "EA1955_s60E_2", "EA1955_s60E_2A", "EA1955_s60E_3A"], "Annual leave",
        "How much annual leave do I get, and what happens to it if I resign?",
        """You get 8, 12 or 16 days of paid annual leave for every 12 months of continuous service, depending on how long you have worked for the same employer [1]. If you resign before taking it, you can take the leave before your contract ends, or your employer must pay you for it [3][4].

| How long you have worked for the employer | Paid annual leave for every 12 months |
|---|---|
| Less than 2 years | 8 days [1] |
| 2 years or more, but less than 5 years | 12 days [1] |
| 5 years or more | 16 days [1] |

## Keeping your leave
- You must take your leave **within 12 months** after the end of each 12 months of service; if you do not, you are no longer entitled to it [2].
- If your employer asks and you agree **in writing** not to take some or all of it, you are paid instead (payment in lieu) [2].
- You are not entitled to the leave for a 12-month period if you were absent without your employer's permission and without reasonable excuse on more than 10% of its working days [1].

## If you resign
- Before the termination of your contract of service (when it ends), you may take the leave due for the previous 12 months of service, plus the leave for the months you completed in your final year [3].
- In that final year, if you have not completed 12 months of continuous service, your leave is in proportion to the completed months [1].
- Leave you have not taken when the contract ends is paid at your **ordinary rate of pay** for every day [4]. The source makes one exception, for an employee dismissed under a dismissal provision it refers to; GetRight did not find that provision among these sources [4]."""),
    _demonstration(
        ["EA1955_s24_1", "EA1955_s24_2"], "Lawful deductions",
        "Can my employer deduct my pay because I came late?",
        """Your employer may make deductions from your wages only in accordance with the Act [1]. The lawful deductions listed in the sources do not mention lateness [2]. GetRight did not find a provision on deductions for lateness, so it cannot say whether such a deduction is allowed.

## Deductions the sources list as lawful
- Recovering an overpayment of wages made by your employer's mistake in the three months before the month of the deduction [2].
- An indemnity you owe your employer under a provision the source refers to [2].
- Recovering an advance of wages, as long as no interest is charged on it [2].
- Deductions authorised by any other written law [2]."""),
]

PROMPTS = {
    "m4-v6": ChatPromptTemplate.from_messages([("system", SYSTEM_RULES_V6), ("human", USER_TEMPLATE)]),
    "m4-v6-fmt": ChatPromptTemplate.from_messages([("system", SYSTEM_RULES_V6_FMT), ("human", USER_TEMPLATE)]),
    "m4-v6-layout": ChatPromptTemplate.from_messages([("system", SYSTEM_RULES_V6_LAYOUT), ("human", USER_TEMPLATE)]),
    "m4-v7": ChatPromptTemplate.from_messages([("system", SYSTEM_RULES_V7), ("human", USER_TEMPLATE)]),
    V8_VERSION: ChatPromptTemplate.from_messages([("system", SYSTEM_RULES), ("human", USER_TEMPLATE)]),
    # Message objects, not templates: demonstration text is sent as is (no {} parsing).
    FEW_SHOT_VERSION: ChatPromptTemplate.from_messages(
        [("system", SYSTEM_RULES)]
        + [m for d in DEMONSTRATIONS for m in (HumanMessage(d.human), AIMessage(d.answer))]
        + [("human", USER_TEMPLATE)]),
}


PROMPT = PROMPTS[PROMPT_VERSION]  # the deployed prompt


def version_for(settings: dict) -> str:
    """The prompt version a generation config selects: `prompt_version` names any arm of PROMPTS; without it,
    `few_shot: true` adds the demonstrations (the readability experiment's switch)."""
    if settings.get("prompt_version"):
        return settings["prompt_version"]
    return FEW_SHOT_VERSION if settings.get("few_shot") else PROMPT_VERSION
