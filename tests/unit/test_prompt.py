"""Tests for src/generation/prompt.py."""
import pytest

from src.generation.prompt import (DEMO_LABEL, DEMONSTRATIONS, INSUFFICIENT, PROMPT, PROMPT_VERSION, PROMPTS,
                                   build_prompt, version_for)
from src.retrieval.schema import RetrievalResult, RetrievedChunk

EA, SWK, MY = "Peninsular Malaysia and Labuan", "Sarawak", "Malaysia"

NOTES = {"sarawak": [{"source": "sarawak_amendment_act_2025", "note": "Act A1754 section 2 substituted worker with employee."}]}


def _chunk(chunk_id, jurisdiction=EA, status="in_force", **fields):
    defaults = {
        "chunk_id": chunk_id, "citation": f"{chunk_id} citation", "statute": "Statute", "section_title": f"{chunk_id} title",
        "chunk_type": "provision", "jurisdiction": jurisdiction, "status": status, "content": f"{chunk_id} text",
        "added_because": "retrieved",
    }
    defaults.update(fields)
    return RetrievedChunk(**defaults)


def _result(chunks, region="peninsular", abstained=False, multiple=False):
    return RetrievalResult(
        query="How many days of annual leave?", region=region, mode="hybrid_rerank", gate_enabled=True,
        jurisdictions_searched=None, jurisdictions_found=sorted({c.jurisdiction for c in chunks}),
        multiple_jurisdictions=multiple, abstained=abstained, abstain_reason="low_score" if abstained else None,
        detected_language="english", gate_score=0.9, threshold=0.0325, statutes_held=["Employment Act 1955"],
        chunks=chunks, expansions_dropped=0, index_version="459843bf28ba",
    )


def _render(prompt):
    system, user = PROMPT.format_messages(**prompt.variables)
    return system.content, user.content


def test_prompt_version_and_sentinel():
    assert PROMPT_VERSION == "m4-v6-layout"  # deployed (author 2026-12-02)
    assert INSUFFICIENT == "INSUFFICIENT_CONTEXT"


def test_blocks_follow_result_order():
    chunks = [_chunk("EA1955_s60E_1"), _chunk("IRA1967_s20_1", MY), _chunk("EA1955_s2_def_wages", added_because="definition_for",
                                                                            linked_from="EA1955_s60E_1")]
    prompt = build_prompt(_result(chunks), NOTES)
    assert [b.chunk_id for b in prompt.blocks] == ["EA1955_s60E_1", "IRA1967_s20_1", "EA1955_s2_def_wages"]
    _, user = _render(prompt)
    assert user.index("[1] EA1955_s60E_1") < user.index("[2] IRA1967_s20_1") < user.index("[3] EA1955_s2_def_wages")


def test_header_built_from_metadata_only():
    chunk = _chunk("EA1955_s60E_1", citation="Employment Act 1955, s. 60E(1)", section_title="Annual leave",
                   content="An employee shall be entitled to paid annual leave of eight days.")
    _, user = _render(build_prompt(_result([chunk]), NOTES))
    assert "[1] Employment Act 1955, s. 60E(1) | Annual leave | Peninsular Malaysia and Labuan | in force\n" \
           "An employee shall be entitled to paid annual leave of eight days." in user


def test_header_without_section_title():
    _, user = _render(build_prompt(_result([_chunk("X_1", section_title=None)]), NOTES))
    assert "[1] X_1 citation | Peninsular Malaysia and Labuan | in force\n" in user


def test_superseded_points_to_amending_block():
    chunks = [_chunk("SWK76_s84_1", SWK, "superseded", amended_by=["A1754_s24"]),
              _chunk("A1754_s24", SWK, added_because="amendment_of", linked_from="SWK76_s84_1")]
    _, user = _render(build_prompt(_result(chunks, "sarawak"), NOTES))
    assert "| Sarawak | SUPERSEDED, amended by A1754_s24 (see block 2)\n" in user


def test_superseded_without_amending_chunk_says_not_shown():
    chunks = [_chunk("SWK76_s84_1", SWK, "superseded", amended_by=["A1754_s24"])]
    _, user = _render(build_prompt(_result(chunks, "sarawak"), NOTES))
    assert "| Sarawak | SUPERSEDED, amended by A1754_s24 (amending text not shown)\n" in user


@pytest.mark.parametrize("status, label", [
    ("deleted", "DELETED"), ("omitted", "OMITTED"), ("not_yet_in_force", "NOT YET IN FORCE"), ("in_force", "in force"),
])
def test_status_labels(status, label):
    _, user = _render(build_prompt(_result([_chunk("X_1", status=status)]), NOTES))
    assert f"| Peninsular Malaysia and Labuan | {label}\n" in user


def test_sarawak_note_only_when_sarawak_chunk():
    note = "Act A1754 section 2 substituted worker with employee."
    with_swk = build_prompt(_result([_chunk("SWK76_s8_1", SWK)], "sarawak"), NOTES)
    without = build_prompt(_result([_chunk("EA1955_s60E_1")]), NOTES)
    assert with_swk.notes == [note] and note in _render(with_swk)[1]
    assert without.notes == [] and note not in _render(without)[1]


def test_in_force_notes_included_verbatim():
    footnote = "*NOTE: section 12A not yet in force."
    _, user = _render(build_prompt(_result([_chunk("IRA1967_s12A", MY, in_force_notes=[footnote])]), NOTES))
    assert footnote in user


def test_region_line():
    assert "User's region: Sabah" in _render(build_prompt(_result([_chunk("X_1")], "sabah"), NOTES))[1]
    assert "User's region: not given" in _render(build_prompt(_result([_chunk("X_1")], None), NOTES))[1]


def test_question_is_last():
    _, user = _render(build_prompt(_result([_chunk("X_1")]), NOTES))
    assert user.rstrip().endswith("Question: How many days of annual leave?")


def test_rules_forbid_advice_and_section_names():
    system, _ = _render(build_prompt(_result([_chunk("X_1")]), NOTES))
    assert "Do not name Acts, Ordinances or section numbers yourself." in system
    assert "Do not tell the user what to decide, and do not give legal advice." in system
    assert "reply exactly INSUFFICIENT_CONTEXT" in system


def test_rules_say_non_current_sources_are_not_current_law():
    system, _ = _render(build_prompt(_result([_chunk("X_1")]), NOTES))  # deployed (m4-v6 wording)
    assert ("A source marked DELETED, OMITTED or NOT YET IN FORCE is not current law. "
            "Do not state it as the current rule; if you mention it, say that it is deleted or not yet in force.") in system
    assert "say that it is deleted, omitted or not yet in force." in PROMPTS["m4-v7"].messages[0].prompt.template


def test_braces_in_content_do_not_break_the_template():
    _, user = _render(build_prompt(_result([_chunk("X_1", content="rate = {monthly rate of pay} / 26")]), NOTES))
    assert "rate = {monthly rate of pay} / 26" in user


def test_abstained_result_raises():
    with pytest.raises(ValueError):
        build_prompt(_result([], abstained=True), NOTES)


def test_rules_ask_for_direct_answer_sections_and_limits_line():
    system, _ = _render(build_prompt(_result([_chunk("X_1")]), NOTES))
    assert "Start with a direct answer to the question in one or two sentences" in system
    assert 'start the line with "## "' in system  # deployed m4-v6-layout keeps m4-v6's heading wording
    assert 'add one line that starts "LIMITS: "' in system
    assert "No markers." in system  # the LIMITS line carries no citation (m4-v5 wording)


def test_rules_use_only_sources_that_bear_on_the_question():
    system, _ = _render(build_prompt(_result([_chunk("X_1")]), NOTES))
    assert "Use only the sources that bear on the question asked" in system
    assert "Answer only from the numbered sources." in system


# A4 (prompt m4-v4): award blocks


def _award(chunk_id="ICA2025_1806_p17", **fields):
    from tests.unit.test_retrieval_schema import AWARD
    return RetrievedChunk(**{**AWARD, "chunk_id": chunk_id, "added_because": "award", "rank": None, **fields})


def test_award_header_says_one_case_and_the_statute_applied():
    _, user = _render(build_prompt(_result([_chunk("IRA1967_s20_1", MY), _award()]), NOTES))
    assert ("[2] Award No. 1806 of 2025, para 17 | AWARD (Industrial Court decision on one case) | "
            "applied: Industrial Relations Act 1967\n"
            "On the issue of whether the Claimant's dismissal was with just cause or excuse ...") in user


def test_award_header_has_no_jurisdiction_status_title_or_parties():
    _, user = _render(build_prompt(_result([_award()]), NOTES))
    header = user.split("Sources:\n\n", 1)[1].splitlines()[0]
    for absent in ("Malaysia |", "in force", "Evaluation of Evidence", "Siti Azmah", "Trapia"):
        assert absent not in header


def test_award_header_without_statutes_applied():
    _, user = _render(build_prompt(_result([_award(statutes_applied=[])]), NOTES))
    assert "[1] Award No. 1806 of 2025, para 17 | AWARD (Industrial Court decision on one case)\n" in user


def test_statute_header_unchanged_beside_an_award():
    chunk = _chunk("EA1955_s60E_1", citation="Employment Act 1955, s. 60E(1)", section_title="Annual leave")
    _, user = _render(build_prompt(_result([chunk, _award()]), NOTES))
    assert "[1] Employment Act 1955, s. 60E(1) | Annual leave | Peninsular Malaysia and Labuan | in force\n" in user


def test_rules_say_an_award_is_one_case_not_a_general_rule():
    system, _ = _render(build_prompt(_result([_chunk("X_1")]), NOTES))
    assert ("A source marked AWARD shows how the Industrial Court decided one case on its facts. "
            "Do not state it as a general rule of law; say that in one case the court held or found ..., and cite it. "
            "Do not name the parties.") in system



# Prompt m4-v5 (2026-11-30, investigation 2026-11-30_dismissal-answer-quality.md)

def test_m4_v5_writes_for_the_user_and_states_conditions_as_conditions():
    system, _ = _render(build_prompt(_result([_chunk("X_1")]), NOTES))
    assert 'Explain in plain English what the law says for the person asking ("you", "your employer").' in system
    assert "is a condition, not the answer" in system and "never assume that fact" in system


def test_m4_v5_never_turns_missing_sources_into_missing_law():
    system, _ = _render(build_prompt(_result([_chunk("X_1")]), NOTES))
    assert "say that GetRight did not find a provision on that point" in system
    assert "Never say or suggest that the law has no rule on it." in system


def test_m4_v5_allows_steps_the_sources_provide_for():
    system, _ = _render(build_prompt(_result([_chunk("X_1")]), NOTES))
    assert "You may describe the steps the sources provide for" in system


def test_m4_v5_asks_for_clarification_and_follow_up_lines():
    system, _ = _render(build_prompt(_result([_chunk("X_1")]), NOTES))
    assert 'add one line that starts "LIMITS: "' in system and "Leave this line out when the answer is complete" in system
    assert "Do not ask about a condition the answer already states" in system
    assert 'add one line that starts "FOLLOW-UPS: "' in system and "Leave this line out otherwise." in system
    assert "Do not repeat a point" in system


# Query understanding (plan 2026-12-01): retrieval uses the understood question, generation sees both.

def test_the_users_own_words_go_along_only_when_the_search_differs():
    chunks = [_chunk("EA1955_s60E_1")]
    result = _result(chunks)
    same = build_prompt(result, NOTES, original=result.query)
    assert same.variables == build_prompt(result, NOTES).variables  # a KEEP prompt is unchanged
    differs = build_prompt(result, NOTES, original="how many day annual leve i get")
    assert differs.variables["question"].startswith(result.query)
    assert "The user's own words (for reference, not a source): how many day annual leve i get" in differs.variables["question"]


# Prompt m4-v7 (2026-12-02, the author's draft, reviewed)

def test_m4_v7_adds_the_authors_approach_and_safeguards():
    system = PROMPTS["m4-v7"].format_messages(**build_prompt(_result([_chunk("X_1")]), NOTES).variables)[0].content
    assert system.startswith("You are GetRight, a Malaysian employment law information assistant.")
    assert "Understand the user's underlying concern before answering." in system
    assert "If the amending text is not among the sources, do not present the superseded wording as current law." in system
    assert "do not apply a provision from another territory to the user's situation" in system


def test_m4_v7_asks_only_for_what_the_display_shows_and_the_sources_support():
    system = PROMPTS["m4-v7"].format_messages(**build_prompt(_result([_chunk("X_1")]), NOTES).variables)[0].content
    assert "No bold text and no tables" in system  # answerText.ts renders headings, bullets and paragraphs only
    assert "at most three short sections" in system
    assert "calculation" not in system.lower()  # no uncitable worked examples (core contribution 1)


# Prompt m4-v8 and m4-v8-2shot (plan 2026-12-02-answer-readability-two-shot.md)

def _system(version):
    return PROMPTS[version].format_messages(**build_prompt(_result([_chunk("X_1")]), NOTES).variables)[0].content


def test_versions_and_the_few_shot_switch():
    assert set(PROMPTS) == {"m4-v6", "m4-v6-fmt", "m4-v6-layout", "m4-v7", "m4-v8.2", "m4-v8.2-2shot"}
    assert PROMPT is PROMPTS["m4-v6-layout"]
    assert version_for({}) == version_for({"few_shot": False}) == "m4-v6-layout"
    assert version_for({"few_shot": True}) == "m4-v8.2-2shot"


def test_m4_v8_keeps_rules_1_to_10_of_m4_v7_word_for_word():
    v7, v8 = _system("m4-v7"), _system("m4-v8.2")
    rules = v7[v7.index("Rules:"):v7.index("Format:")].strip()
    assert rules in v8
    assert _system("m4-v8.2-2shot") == v8  # the two-shot arm differs only in its demonstrations


def test_m4_v8_lets_the_model_choose_the_format():
    system = _system("m4-v8.2")
    assert "No bold text and no tables" not in system and "at most three" not in system
    assert "three or more parallel items" in system and "Every table cell that states the law needs its own marker" in system
    assert "Use bold (**like this**) only for a few key entitlements, amounts, conditions or deadlines" in system
    assert "Keep a simple answer short." in system


def test_m4_v8_keeps_legal_terms_synthesises_and_avoids_false_exclusivity():
    system = _system("m4-v8.2")
    assert "keep the term and explain it in plain words; never replace it" in system
    assert "state each rule once" in system
    assert "11. Never present a condition in a source as the only situation" in system


def test_two_shot_messages_come_before_the_real_question_and_are_labelled():
    variables = build_prompt(_result([_chunk("X_1")]), NOTES).variables
    messages = PROMPTS["m4-v8.2-2shot"].format_messages(**variables)
    assert [m.type for m in messages] == ["system", "human", "ai", "human", "ai", "human"]
    assert all(m.content.startswith(DEMO_LABEL + "\n") for m in messages[1:5:2])
    assert messages[-1].content == PROMPTS["m4-v8.2"].format_messages(**variables)[1].content
    assert len(PROMPTS["m4-v8.2"].format_messages(**variables)) == 2


def test_demonstration_sources_are_the_corpus_text():
    import json
    corpus = {}
    with open("data/processed/chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            corpus[chunk["chunk_id"]] = chunk
    for demo in DEMONSTRATIONS:
        for n, chunk in enumerate(demo.chunks, start=1):
            source = corpus[chunk.chunk_id]
            assert (chunk.content, chunk.citation, chunk.section_title, chunk.jurisdiction, chunk.status) == (
                source["content"], source["citation"], source["section_title"], source["jurisdiction"], source["status"])
            assert f"[{n}] {source['citation']}" in demo.human
    assert [c.chunk_id for c in DEMONSTRATIONS[0].chunks] == ["EA1955_s60E_1", "EA1955_s60E_2", "EA1955_s60E_2A", "EA1955_s60E_3A"]
    # Shot 2 never shows s.24(8) without its s.24(9) exceptions: only s.24(1) and (2) (the author's instruction).
    assert [c.chunk_id for c in DEMONSTRATIONS[1].chunks] == ["EA1955_s24_1", "EA1955_s24_2"]


def test_demonstration_answers_cite_only_their_own_blocks():
    from src.generation.citations import resolve
    for demo in DEMONSTRATIONS:
        resolved = resolve(demo.answer, demo.chunks)
        assert resolved.invalid_markers == [] and resolved.provision_mentions == []
        assert len(resolved.citations) == len(demo.chunks)
    assert resolve(DEMONSTRATIONS[0].answer, DEMONSTRATIONS[0].chunks).uncited_sentences == 0  # every table cell marked
    assert "unlawful" not in DEMONSTRATIONS[1].answer.lower()  # incomplete evidence: no conclusion either way
    assert "GetRight did not find a provision" in DEMONSTRATIONS[1].answer


def test_m4_v8_1_names_no_act_or_section_and_keeps_awards_as_cases():
    # Revision 1 (dev run 2026-12-02): m4-v8 named "Section 92" and Acts in 3 answers and turned awards into a rule in 2.
    system = _system("m4-v8.2")
    assert "A legal term is a word for a legal idea, never the name of an Act, Ordinance or section" in system
    assert "even when the user or a source names one" in system
    assert "Combining sources never turns an AWARD into a general rule" in system


def test_m4_v8_2_ends_with_a_check_list_for_markers_names_and_awards():
    system = _system("m4-v8.2")
    tail = system[system.index("Before you reply, check that:"):]
    assert system.endswith(tail) and "even when the question names one" in tail
    assert "every sentence, bullet point and table cell that states the law ends with its marker" in tail
    assert 'no summary or "so" sentence turns awards into a general rule' in tail


# m4-v6-fmt (plan 2026-12-02-m4-v6-formatting-only.md): m4-v6 with only its layout bullet replaced

def test_m4_v6_fmt_is_m4_v6_with_only_the_layout_bullet_replaced():
    from src.generation.prompt import V6_LAYOUT_BULLET, V6_FMT_LAYOUT_BULLETS
    v6, fmt = _system("m4-v6"), _system("m4-v6-fmt")
    assert V6_LAYOUT_BULLET in v6 and V6_LAYOUT_BULLET not in fmt
    assert fmt == v6.replace(V6_LAYOUT_BULLET, V6_FMT_LAYOUT_BULLETS)
    assert "No bold text and no tables" not in fmt


def test_m4_v6_fmt_allows_bold_tables_and_adaptive_layout_and_has_no_demonstrations():
    fmt = _system("m4-v6-fmt")
    assert "**like this**" in fmt and "important amounts, deadlines and entitlements" in fmt
    assert "Markdown table" in fmt and "marker in every cell that states the law" in fmt
    assert "short paragraphs" in fmt and "Keep a simple answer short." in fmt and "at most three" in fmt
    assert DEMO_LABEL not in fmt
    assert len(PROMPTS["m4-v6-fmt"].format_messages(**build_prompt(_result([_chunk("X_1")]), NOTES).variables)) == 2


# m4-v6-layout (plan 2026-12-02-m4-v6-layout-only.md): the final prompt experiment

def test_m4_v6_layout_keeps_every_m4_v6_layout_sentence_except_no_bold_and_no_tables():
    from src.generation.prompt import V6_LAYOUT_BULLET, V6_LAYOUT_ONLY_BULLETS
    v6, layout = _system("m4-v6"), _system("m4-v6-layout")
    assert layout == v6.replace(V6_LAYOUT_BULLET, V6_LAYOUT_ONLY_BULLETS)
    for kept in ("- Then add at most three short sections, only for what the direct answer has not already said.",
                 'For each section, start the line with "## " and a plain heading, for example "## What your employer '
                 'must pay" or "## What you can do".',
                 'Under each heading write short bullet points starting with "- "',
                 "Do not repeat a point you have already made."):
        assert kept in V6_LAYOUT_BULLET and kept in layout
    assert "No bold text and no tables" not in layout and "Keep a simple answer short" not in layout
    assert "or a short paragraph where that reads more clearly" in layout
    assert "**like this**" in layout and "Markdown table" in layout and "marker in every cell that states the law" in layout
    assert DEMO_LABEL not in layout


def test_prompt_version_can_be_chosen_in_config():
    assert version_for({"prompt_version": "m4-v6-layout", "few_shot": True}) == "m4-v6-layout"
    assert version_for({"few_shot": True}) == "m4-v8.2-2shot"
