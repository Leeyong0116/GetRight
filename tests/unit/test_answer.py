"""Tests for src/generation/answer.py, with LangChain's fake chat model (no server)."""
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.generation.answer import Answerer, abstention_message, resolver_settings
from src.generation.condense import Turn
from src.generation.prompt import PROMPT_VERSION
from src.retrieval.schema import RetrievalResult, RetrievedChunk

EA, SWK = "Peninsular Malaysia and Labuan", "Sarawak"

CONFIG = {
    "corpus": {"documents": [
        {"short_name": "Employment Act 1955", "jurisdiction_label": EA},
        {"short_name": "Labour Ordinance (Sarawak)", "jurisdiction_label": SWK,
         "currency_caveat": "The text held here incorporates amendments only up to 31 July 2006.\n"},
    ]},
    "jurisdiction_notes": {"sarawak": [{"note": "Act A1754 section 2 substituted worker with employee."}]},
    "generation": {"model": "Qwen/Qwen3-14B-AWQ", "temperature": 0, "seed": 0, "retries": 3},
}


class CountingFake(GenericFakeChatModel):
    calls: int = 0

    def _generate(self, *args, **kwargs):
        self.calls += 1
        return super()._generate(*args, **kwargs)


def _fake(text, finish_reason="stop"):
    message = AIMessage(content=text, response_metadata={"finish_reason": finish_reason, "model_name": "Qwen/Qwen3-14B-AWQ"},
                        usage_metadata={"input_tokens": 900, "output_tokens": 40, "total_tokens": 940})
    return CountingFake(messages=iter([message]))


def _chunk(chunk_id, jurisdiction=EA, statute="Employment Act 1955", **fields):
    return RetrievedChunk(**{"chunk_id": chunk_id, "citation": f"{statute}, {chunk_id}", "statute": statute,
                             "chunk_type": "provision", "jurisdiction": jurisdiction, "status": "in_force",
                             "content": f"{chunk_id} text", "added_because": "retrieved", **fields})


def _result(chunks, abstained=False, reason=None, region="peninsular"):
    return RetrievalResult(
        query="How many days of annual leave?", region=region, mode="hybrid_rerank", gate_enabled=True,
        jurisdictions_searched=None, jurisdictions_found=[], multiple_jurisdictions=False, abstained=abstained,
        abstain_reason=reason, detected_language="english", gate_score=0.9, threshold=0.0325,
        statutes_held=["Employment Act 1955 (Act 265), Peninsular Malaysia and Labuan", "Industrial Relations Act 1967 (Act 177), Malaysia"],
        chunks=chunks, expansions_dropped=0, index_version="459843bf28ba",
    )


def test_abstained_result_makes_no_call():
    model = _fake("should not be used")
    answer = Answerer(model, CONFIG).answer(_result([], abstained=True, reason="low_score"))
    assert model.calls == 0
    assert answer.status == "abstained" and answer.answer is None and answer.generator is None
    assert answer.abstention.reason == "low_score"
    assert answer.abstention.statutes_held == _result([]).statutes_held
    assert answer.abstention.message == abstention_message("low_score")


def test_a_low_score_decline_says_no_match_not_out_of_scope():
    """Plan 2026-12-01: the law may be held; the wording did not match. The statutes are listed by the page."""
    message = abstention_message("low_score")
    assert message.startswith("GetRight could not find a provision that clearly matches this question")
    assert '"wages" instead of "salary"' in message and "Department of Labour" in message
    assert "outside" not in message and "Employment Act" not in message
    assert abstention_message("no_candidates") == message


def test_language_and_clarify_messages():
    assert abstention_message("language").startswith("GetRight answers questions in English only.")
    assert abstention_message("clarify") == "Your question could mean more than one thing. Which do you mean?"


def test_answered_fields():
    chunks = [_chunk("EA1955_s60E_1"), _chunk("EA1955_s60E_2")]
    model = _fake("You get eight days a year in your first two years of service [2].")
    answer = Answerer(model, CONFIG).answer(_result(chunks))
    assert model.calls == 1
    assert answer.status == "answered"
    assert answer.answer == "You get eight days a year in your first two years of service [1]."
    assert [(c.number, c.chunk_id) for c in answer.citations] == [(1, "EA1955_s60E_2")]
    assert answer.context_chunk_ids == ["EA1955_s60E_1", "EA1955_s60E_2"]
    assert answer.index_version == "459843bf28ba"
    assert (answer.generator.model, answer.generator.prompt_version, answer.generator.prompt_tokens) == (
        "Qwen/Qwen3-14B-AWQ", PROMPT_VERSION, 900)
    assert answer.generator.latency_ms is not None and answer.generator.extra_body is None


def test_the_provider_body_is_recorded_with_every_answer():
    """An evaluation run states its thinking setting (2026-12-01 thinking experiment)."""
    config = {**CONFIG, "generation": {**CONFIG["generation"], "extra_body": {"thinking": {"type": "disabled"}}}}
    answer = Answerer(_fake("Eight days [1]."), config).answer(_result([_chunk("EA1955_s60E_1")]))
    assert answer.generator.extra_body == {"thinking": {"type": "disabled"}}


def test_the_resolver_can_use_its_own_model():
    answer_model, resolve_model = _fake("unused"), _fake("KEEP")
    answerer = Answerer(answer_model, CONFIG, resolve_model=resolve_model)
    answerer.resolve("How long is maternity leave?", [Turn("What is a rest day?", "One day a week [1].", ["[1] s. 59(1)"])])
    assert (answer_model.calls, resolve_model.calls) == (0, 1)


def test_resolver_settings_override_only_what_they_name():
    settings = {"model": "deepseek-flash", "max_tokens": 1024, "extra_body": {"thinking": {"type": "enabled"}},
                "resolver_overrides": {"extra_body": {"thinking": {"type": "disabled"}}}}
    assert resolver_settings(settings) == {"model": "deepseek-flash", "max_tokens": 1024,
                                           "extra_body": {"thinking": {"type": "disabled"}}}
    assert resolver_settings({"model": "m"}) == {"model": "m"}


def test_insufficient_context_status():
    answer = Answerer(_fake("INSUFFICIENT_CONTEXT"), CONFIG).answer(_result([_chunk("EA1955_s60E_1")]))
    assert answer.status == "insufficient_context"
    assert answer.answer is None and answer.citations == []


def test_insufficient_context_with_trailing_full_stop():
    assert Answerer(_fake("INSUFFICIENT_CONTEXT."), CONFIG).answer(_result([_chunk("X_1")])).status == "insufficient_context"


def test_sentinel_after_explanation_is_insufficient_context():
    reply = "The sources do not say how much rent may be charged. INSUFFICIENT_CONTEXT"
    answer = Answerer(_fake(reply), CONFIG).answer(_result([_chunk("X_1")]))
    assert answer.status == "insufficient_context"
    assert answer.answer is None and answer.citations == []


def test_sentinel_before_explanation_is_insufficient_context():
    reply = "INSUFFICIENT_CONTEXT\n\nThe sources only cover annual leave [1]."
    assert Answerer(_fake(reply), CONFIG).answer(_result([_chunk("X_1")])).status == "insufficient_context"


def test_non_current_citations_flagged():
    chunks = [_chunk("A1754_s52_122J", "Sarawak", "Labour Ordinance of Sarawak (Amendment) Act 2025", status="not_yet_in_force"),
              _chunk("SWK76_s75A_4", "Sarawak", "Labour Ordinance (Sarawak)", status="deleted"),
              _chunk("SWK76_s8_1", "Sarawak", "Labour Ordinance (Sarawak)")]
    answer = Answerer(_fake("Rent rules exist [1]. Minimum rates applied [2]. Contracts must be written [3]."),
                      CONFIG).answer(_result(chunks, region="sarawak"))
    assert answer.checks.non_current_citations == ["A1754_s52_122J", "SWK76_s75A_4"]


def test_superseded_cited_without_its_amendment_is_non_current():
    chunks = [_chunk("SWK76_s84_1", "Sarawak", "Labour Ordinance (Sarawak)", status="superseded", amended_by=["A1754_s24"]),
              _chunk("A1754_s24", "Sarawak", "Labour Ordinance of Sarawak (Amendment) Act 2025")]
    alone = Answerer(_fake("Maternity leave is sixty days [1]."), CONFIG).answer(_result(chunks, region="sarawak"))
    paired = Answerer(_fake("Maternity leave is ninety-eight days [1][2]."), CONFIG).answer(_result(chunks, region="sarawak"))
    assert alone.checks.non_current_citations == ["SWK76_s84_1"]
    assert paired.checks.non_current_citations == []


def test_external_dependencies_from_cited_chunks_only():
    chunks = [_chunk("EA1955_s60J_1", cross_references_external=["Termination Regulations"]),
              _chunk("EA1955_s2_1", cross_references_external=["Minimum Wages Order"])]
    answer = Answerer(_fake("Benefits are paid on termination of the contract [1]."), CONFIG).answer(_result(chunks))
    assert answer.external_dependencies == ["Termination Regulations"]


def test_notes_include_jurisdiction_note_and_cited_statute_caveat():
    chunks = [_chunk("SWK76_s84_1", SWK, "Labour Ordinance (Sarawak)")]
    answer = Answerer(_fake("Maternity leave is ninety-eight days [1]."), CONFIG).answer(_result(chunks, region="sarawak"))
    assert answer.notes == ["Act A1754 section 2 substituted worker with employee.",
                            "The text held here incorporates amendments only up to 31 July 2006."]


def test_checks_filled():
    answer = Answerer(_fake("Under section 60E you get eight days [1]. A long sentence with no marker here at all.", "length"),
                      CONFIG).answer(_result([_chunk("X_1")]))
    assert answer.checks.truncated is True
    assert answer.checks.provision_mentions == ["section 60E"]
    assert answer.checks.uncited_sentences == 1


def test_empty_reply_error_has_no_query_text():
    import pytest

    from src.generation.llm import GeneratorError

    answerer = Answerer(_fake(""), CONFIG)
    with pytest.raises(GeneratorError) as raised:
        answerer.answer(_result([_chunk("EA1955_s59_1")], region="peninsular"))
    assert "annual leave" not in str(raised.value)


STRUCTURED = ("Your employer may dismiss you without notice only in some cases [1].\n\n"
              "## When it is allowed\n- After due inquiry, for misconduct [1].\n\n"
              "LIMITS: The sources do not show whether your own dismissal was lawful.")


def test_limits_line_becomes_its_own_field():
    answer = Answerer(_fake(STRUCTURED), CONFIG).answer(_result([_chunk("EA1955_s14_1")]))
    assert answer.limits == "The sources do not show whether your own dismissal was lawful."
    assert "LIMITS" not in answer.answer
    assert answer.answer.endswith("- After due inquiry, for misconduct [1].")
    assert "## When it is allowed" in answer.answer


def test_markers_on_the_limits_line_are_dropped_not_cited():
    reply = "Eight days [1].\nLIMITS: Whether [2] covers you depends on your contract [2]."
    answer = Answerer(_fake(reply), CONFIG).answer(_result([_chunk("EA1955_s60E_1"), _chunk("EA1955_s60E_2")]))
    assert answer.limits == "Whether covers you depends on your contract."
    assert [c.chunk_id for c in answer.citations] == ["EA1955_s60E_1"]


def test_no_limits_line_gives_none():
    answer = Answerer(_fake("Eight days [1]."), CONFIG).answer(_result([_chunk("EA1955_s60E_1")]))
    assert answer.limits is None


def test_insufficient_context_has_no_limits():
    answer = Answerer(_fake("INSUFFICIENT_CONTEXT\nLIMITS: none"), CONFIG).answer(_result([_chunk("X_1")]))
    assert answer.status == "insufficient_context" and answer.limits is None


def test_award_rule_sentences_check_is_filled():
    """A4: a sentence citing an award as a general rule is counted (evaluation only)."""
    from tests.unit.test_retrieval_schema import AWARD
    award = RetrievedChunk(**{**AWARD, "added_because": "award", "rank": None})
    model = _fake("A workman may make representations [1]. The employer bears the burden of proof [2].")
    answer = Answerer(model, CONFIG).answer(_result([_chunk("IRA1967_s20_1"), award]))
    assert answer.checks.award_rule_sentences == 1
    assert answer.citations[1].doc_type == "award" and answer.generator.prompt_version == PROMPT_VERSION


def test_external_dependencies_leave_out_statutes_the_corpus_holds():
    """Only statutes GetRight does not hold are flagged; matching is exact on the registry name
    (optionally with its act number), so a different statute with a similar name stays flagged."""
    config = {**CONFIG, "corpus": {"documents": [
        {"short_name": "Employment Act 1955", "act_number": "Act 265", "jurisdiction_label": EA},
        {"short_name": "Industrial Relations Act 1967", "act_number": "Act 177", "jurisdiction_label": "Malaysia"},
    ]}}
    named = ["Employment Act 1955 [Act 265]", "Employment Act 1955", "industrial relations act 1967  [Act 177]",
             "Employment (Amendment) Act 2022", "Employment Act 1955 [Act 999]",
             "Workmen’s Compensation Act 1952 [Act 273]", "Minimum Wages Order 2022"]
    answer = Answerer(_fake("Leave is eight days [1]."), config).answer(
        _result([_chunk("EA1955_s60E_1", cross_references_external=named)]))
    assert answer.external_dependencies == ["Employment (Amendment) Act 2022", "Employment Act 1955 [Act 999]",
                                            "Minimum Wages Order 2022", "Workmen’s Compensation Act 1952 [Act 273]"]



# Prompt m4-v5: the FOLLOW-UPS line becomes suggested questions, checked like LIMITS

def test_follow_ups_line_becomes_suggested_questions():
    reply = ("Your employer must give notice [1].\nLIMITS: Was there an inquiry into misconduct before you were dismissed?\n"
             "FOLLOW-UPS: How much notice must my employer give? | What can I do about unpaid wages? | Can I claim pay in lieu?")
    answer = Answerer(_fake(reply), CONFIG).answer(_result([_chunk("EA1955_s12_2")]))
    assert answer.follow_up_questions == ["How much notice must my employer give?", "What can I do about unpaid wages?",
                                          "Can I claim pay in lieu?"]
    assert answer.limits == "Was there an inquiry into misconduct before you were dismissed?"
    assert "FOLLOW-UPS" not in answer.answer and "LIMITS" not in answer.answer


def test_follow_ups_keep_only_short_plain_questions():
    """No markers, no statements, at most 3 and at most 120 characters: a suggestion is never a legal claim."""
    reply = ("Eight days [1].\nFOLLOW-UPS: Is that paid [1]? | You are owed 16 days. | " + "Why " * 40 + "? | "
             "What about sick leave? | Can I carry leave over? | What about rest days? | And public holidays?")
    answer = Answerer(_fake(reply), CONFIG).answer(_result([_chunk("EA1955_s60E_1")]))
    assert answer.follow_up_questions == ["What about sick leave?", "Can I carry leave over?", "What about rest days?"]


def test_no_follow_ups_line_gives_an_empty_list():
    answer = Answerer(_fake("Eight days [1]."), CONFIG).answer(_result([_chunk("EA1955_s60E_1")]))
    assert answer.follow_up_questions == []


def test_prompt_version_follows_the_few_shot_switch_or_the_given_version():
    result = _result([_chunk("EA1955_s60E_1")])
    two_shot = {**CONFIG, "generation": {**CONFIG["generation"], "few_shot": True}}
    assert Answerer(_fake("Eight days [1]."), two_shot).answer(result).generator.prompt_version == "m4-v8.2-2shot"
    assert Answerer(_fake("Eight days [1]."), CONFIG).answer(result).generator.prompt_version == "m4-v6-layout"
    assert Answerer(_fake("Eight days [1]."), two_shot, prompt_version="m4-v7").answer(result).generator.prompt_version == "m4-v7"


def test_translation_uses_the_answer_model_and_is_checked():
    """Plan 2026-12-06 translation layer: the answer model's settings (thinking on), never the resolver's."""
    answer_model, resolve_model = _fake("  How many days of sick leave?  "), _fake("unused")
    answerer = Answerer(answer_model, CONFIG, resolve_model=resolve_model)
    assert answerer.translate("Berapa hari cuti sakit?") == "How many days of sick leave?"
    assert (answer_model.calls, resolve_model.calls) == (1, 0)
    assert Answerer(_fake("Berapa hari cuti sakit?"), CONFIG).translate("Berapa hari cuti sakit?") is None
