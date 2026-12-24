"""Tests for src/generation/condense.py: the follow-up resolver (plan 2026-11-30, Section 8)."""
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.generation.condense import (RESOLVE_PROMPT, RESOLVE_RULES, Resolution, Turn, format_history,
                                     parse_resolution, resolve)

LEAVE = Turn(question="How many days of annual leave do I get?",
             answer="You get 8, 12 or 16 days a year depending on your length of service [1].",
             citations=("[1] Employment Act 1955, s. 60E(1)",))
SOURCES = Turn(question="When must my employer pay my wages?",
               answer="Wages must be paid within seven days after the wage period [1]. Overtime is paid later [2].",
               citations=("[1] Employment Act 1955, s. 19(1)", "[2] Employment Act 1955, s. 19(1A)"))


def test_keep_uses_the_exact_original_question():
    question = "can my employer deduct  money for uniforms??"
    assert parse_resolution("KEEP", question, [LEAVE]) == Resolution("keep", question)
    assert parse_resolution("keep.", question, [LEAVE]) == Resolution("keep", question)


def test_a_valid_rewrite_is_used():
    text = "REWRITE: How many days of annual leave do I get if I have worked for my employer for 6 years?"
    result = parse_resolution(text, "What if I've worked there for 6 years?", [LEAVE])
    assert result == Resolution("rewrite", "How many days of annual leave do I get if I have worked for my employer for 6 years?")


def test_a_rewrite_may_use_what_the_previous_answer_and_its_sources_name():
    text = "REWRITE: What does Employment Act 1955, s. 19(1A) say about when overtime is paid?"
    assert parse_resolution(text, "Can you explain the second one?", [SOURCES]).decision == "rewrite"


def test_unclear_is_never_guessed():
    assert parse_resolution("UNCLEAR", "Can you explain the second one?", [LEAVE]) == Resolution(
        "unclear", "Can you explain the second one?")


def test_a_rewrite_adding_a_number_nobody_stated_is_unclear():
    text = "REWRITE: How many days of annual leave do I get after 10 years?"
    assert parse_resolution(text, "What if I've worked longer?", [LEAVE]).decision == "unclear"


def test_a_rewrite_adding_an_act_nobody_named_is_unclear():
    text = "REWRITE: How many days of annual leave does the Industrial Relations Act give?"
    assert parse_resolution(text, "And under the other law?", [LEAVE]).decision == "unclear"


def test_a_rewrite_that_is_too_long_or_empty_is_unclear():
    assert parse_resolution("REWRITE: " + "very " * 80 + "long?", "What if?", [LEAVE]).decision == "unclear"
    assert parse_resolution("REWRITE:", "What if?", [LEAVE]).decision == "unclear"


def test_an_unreadable_reply_is_unclear_never_a_guess():
    # Final review 2026-11-30: a follow-up whose meaning was not established is not searched.
    for reply in ("", "Sure! Here is the question.", "I think the user means leave.", "KEEP it as it is"):
        assert parse_resolution(reply, "Is it paid?", [LEAVE]) == Resolution("unclear", "Is it paid?")


def test_history_shows_questions_answers_and_source_labels_marked_as_not_sources():
    text = format_history([LEAVE, SOURCES])
    assert text.index("How many days of annual leave") < text.index("When must my employer pay")
    assert "[2] Employment Act 1955, s. 19(1A)" in text
    assert "not a legal source" in text


def test_rules_put_the_latest_question_first_and_forbid_answers_as_evidence():
    assert "the latest question wins" in RESOLVE_RULES
    # independence (2026-11-30 test: "this amendment" after an unrelated turn picked up that turn's Act)
    assert "on a different topic" in RESOLVE_RULES and "Never add the name of an Act" in RESOLVE_RULES
    assert "Do not answer the question" in RESOLVE_RULES
    assert "UNCLEAR" in RESOLVE_RULES and "KEEP" in RESOLVE_RULES


def test_resolve_calls_the_model_once_with_the_conversation():
    message = AIMessage(content="REWRITE: How many days of annual leave do I get if I have worked for 6 years?",
                        response_metadata={"finish_reason": "stop", "model_name": "fake"})
    chain = RESOLVE_PROMPT | GenericFakeChatModel(messages=iter([message]))
    result = resolve(chain, "What if I have worked for 6 years?", [LEAVE], retries=0)
    assert result == Resolution("rewrite", "How many days of annual leave do I get if I have worked for 6 years?")


# Query understanding for every question (plan 2026-12-01, Section 7)

def test_a_first_question_is_never_unclear_it_falls_back_to_the_users_text():
    q = "can my emplyer cut my salery"
    for reply in ("UNCLEAR", "", "Sure, here it is", "REWRITE: Can my employer deduct 50 ringgit from my wages?"):
        assert parse_resolution(reply, q, []) == Resolution("keep", q)


def test_a_normalising_rewrite_of_a_first_question_is_used():
    result = parse_resolution("REWRITE: Can my employer make deductions from my wages?", "can my emplyer cut my salery", [])
    assert result == Resolution("rewrite", "Can my employer make deductions from my wages?")


def test_a_rewrite_that_drops_a_number_is_rejected():
    q = "my company 8 hrs a day 6 days a week, can they make it 5 days?"
    assert parse_resolution("REWRITE: Can my employer change my working week to 5 days?", q, []) == Resolution("keep", q)
    assert parse_resolution("REWRITE: How many days of leave do I get?", "What if I've worked 6 years?", [LEAVE]).decision == "unclear"


def test_numbers_in_words_and_digits_count_as_the_same_fact():
    text = "REWRITE: My employer has not paid my wages for two months. What can I do?"
    assert parse_resolution(text, "my boss never pay my salary for 2 month", []).decision == "rewrite"
    text = "REWRITE: What are the requirements for seven days of paid paternity leave?"
    assert parse_resolution(text, "requirements for 7 day paternity leave w pay?", []).decision == "rewrite"


def test_no_history_says_so():
    assert format_history([]) == "No earlier conversation."


def test_rules_normalise_wording_and_keep_every_fact():
    assert "medical certificate" in RESOLVE_RULES and "domestic servant" in RESOLVE_RULES
    assert "Keep every fact" in RESOLVE_RULES and "Do not translate" in RESOLVE_RULES


def test_a_faithful_rewrite_of_a_long_question_is_not_cut_off():
    """Bug found in the first follow-up run (2026-12-01): a 300-character cap made for short follow-ups
    rejected normalised long questions (266 to 310 characters), so they became UNCLEAR after any turn."""
    q = ("My normal working hours are 10am-7pm with 1 hour lunch, but my boss now makes us work 8.45am-10pm with "
         "half an hour for each meal. For OT we only get paid x1.5 for the first 40 hours of the month, and after "
         "that only x1 per hour. Can I actually sue my boss for this?")
    rewrite = ("REWRITE: My normal working hours are 10am to 7pm with a one-hour lunch, but my employer now makes us "
               "work from 8.45am to 10pm with half an hour for each meal. For overtime we are paid only x1.5 for "
               "the first 40 hours of the month, and after that only x1 per hour. Can I take legal action against my employer?")
    assert parse_resolution(rewrite, q, [LEAVE]).decision == "rewrite"
    assert parse_resolution("REWRITE: " + "very " * 80 + "long?", "What if?", [LEAVE]).decision == "unclear"


# Clarification (plan docs/plans/2026-12-01-recovery-suggestions.md)

CUT = "can my emplyer cut my salery"
DEDUCT, REDUCE = "Can my employer make deductions from my wages?", "Can my employer reduce my wages?"


def test_clarify_gives_two_checked_options():
    assert parse_resolution(f"CLARIFY: {DEDUCT} | {REDUCE}", CUT, []) == Resolution("clarify", CUT, (DEDUCT, REDUCE))


def test_clarify_with_a_bad_or_missing_option_falls_back():
    assert parse_resolution(f"CLARIFY: {DEDUCT} | Can my employer reduce my wages by 10 percent?", CUT, []) == Resolution("keep", CUT)
    assert parse_resolution(f"CLARIFY: {DEDUCT}", CUT, []) == Resolution("keep", CUT)
    assert parse_resolution(f"CLARIFY: {DEDUCT}", "Is it cut?", [LEAVE]).decision == "unclear"


def test_rules_fix_the_keep_and_terminology_conflict_and_allow_clarify():
    assert "even when it is spelled correctly" in RESOLVE_RULES and "CLARIFY" in RESOLVE_RULES
    assert "materially different" in RESOLVE_RULES


def test_a_meaning_the_user_chose_carries_over_to_a_follow_up():
    """2026-12-02: after picking "deduction" from a clarification, "how much can he cut" was rewritten as a
    reduction. The earlier conversation decides between meanings; only a clear change of meaning overrides it."""
    assert "nothing in the question or the earlier conversation decides between them" in RESOLVE_RULES
    assert "If the user already chose one meaning" in RESOLVE_RULES
    assert "keeps that meaning" in RESOLVE_RULES and "unless the latest question clearly changes it" in RESOLVE_RULES
