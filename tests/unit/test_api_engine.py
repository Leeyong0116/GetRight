"""Tests for src/api/engine.py, on fakes (no models, no database, no generator)."""
import logging
import threading

import pytest

from src.generation.llm import GeneratorError, GeneratorNotConfigured, SessionExpired
from src.generation.prompt import PROMPT_VERSION
from src.generation.schema import DISCLAIMER
from tests.unit.api_fakes import CONFIG, STATUTES, FakeAnswerer, engine_with


def test_ask_uses_configured_mode_with_gate():
    engine, retriever, _ = engine_with()
    engine.ask("q", "sabah")
    assert retriever.seen == [("q", "sabah", "hybrid_rerank", True)]


def test_retrieve_is_serialised():
    engine, retriever, _ = engine_with(delay=0.05)
    threads = [threading.Thread(target=engine.retrieve, args=("q", None)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert retriever.max_active == 1 and retriever.calls == 4


def test_answerer_built_once():
    engine, _, built = engine_with()
    for _ in range(3):
        engine.ask("q", None)
    assert len(built) == 1


def test_answerer_not_built_for_abstention():
    engine, _, built = engine_with()
    assert engine.ask("Berapa hari cuti?", None).status == "abstained"
    assert engine.ask("Berapa hari cuti?", None).abstention.reason == "language"
    assert built == []


def test_abstention_needs_no_generator_settings():
    engine, _, _ = engine_with(factory_error=GeneratorNotConfigured("OOD_COOKIE_SECRET is not set; add it to .env"))
    answer = engine.ask("Berapa hari cuti?", None)
    assert answer.status == "abstained" and answer.abstention.reason == "language"
    assert answer.generator is None and answer.citations == []


def test_late_session_expiry_keeps_a_newer_answerer():
    """A stale answerer failing after another request rebuilt the answerer must not drop the new one."""
    engine, _, _ = engine_with()
    fresh = FakeAnswerer()

    class Stale:
        def answer(self, result, original=None):
            engine._answerer = fresh  # another request rebuilt it from a refreshed .env meanwhile
            raise SessionExpired("cookie expired")

    engine._answerer = Stale()
    with pytest.raises(SessionExpired):
        engine.ask("q", None)
    assert engine._answerer is fresh


def test_session_expired_drops_answerer():
    engine, _, built = engine_with([FakeAnswerer(error=SessionExpired("cookie expired")), FakeAnswerer()])
    with pytest.raises(SessionExpired):
        engine.ask("q", None)
    assert engine.ask("q", None).status == "answered"
    assert len(built) == 2


def test_other_generator_error_keeps_answerer():
    engine, _, built = engine_with([FakeAnswerer(error=GeneratorError("server 500"))])
    for _ in range(2):
        with pytest.raises(GeneratorError):
            engine.ask("q", None)
    assert len(built) == 1


def test_provision_lists_section_siblings():
    engine, _, _ = engine_with()
    provision = engine.provision("EA1955_s59_2")
    assert provision.section_chunk_ids == ["EA1955_s59_1", "EA1955_s59_2"]
    assert provision.content.endswith("provided that the proviso stays.")
    assert provision.amended_by == []


def test_provision_of_an_award_chunk_has_no_section_siblings():
    """A3: award chunks have section None; the panel gets the paragraph alone."""
    from src.api.engine import Engine
    from tests.unit.api_fakes import CHUNKS, FakeRetriever
    from tests.unit.test_retrieval_schema import AWARD

    engine = Engine(FakeRetriever(chunks={**CHUNKS, AWARD["chunk_id"]: AWARD}), FakeAnswerer, CONFIG)
    provision = engine.provision(AWARD["chunk_id"])
    assert provision.section is None and provision.section_chunk_ids == [AWARD["chunk_id"]]
    assert provision.citation == "Award No. 1806 of 2025, para 17" and provision.jurisdiction == "Malaysia"
    # A4: the panel header fields for an award
    assert (provision.doc_type, provision.case_name, provision.case_number, provision.award_number) == (
        "award", "Siti Azmah binti Mat Taib v Trapia Malaysia Sdn. Bhd.", "10/4-1123/24", "1806 of 2025")
    assert (provision.award_date, provision.chairman, provision.venue, provision.paragraph) == (
        "2025-11-25", "Zulhelmy bin Hasan", "Ipoh, Perak", 17)
    assert provision.statutes_applied == ["Industrial Relations Act 1967"]


def test_provision_of_a_statute_chunk_has_no_award_fields():
    engine, _, _ = engine_with()
    provision = engine.provision("EA1955_s59_2")
    assert provision.doc_type == "statute" and provision.case_name is None and provision.statutes_applied == []


def test_provision_unknown_is_none():
    engine, _, _ = engine_with()
    assert engine.provision("nope") is None


def test_meta():
    meta = engine_with()[0].meta()
    assert meta.statutes_held == STATUTES
    assert meta.regions == CONFIG["retrieval"]["regions"]
    assert meta.prompt_version == PROMPT_VERSION and meta.model == "Qwen/Qwen3-14B-AWQ"
    assert meta.index_version == "test-index" and meta.disclaimer == DISCLAIMER


def test_logs_never_contain_text(caplog):
    caplog.set_level(logging.DEBUG, logger="getright.api")
    engine, _, _ = engine_with()
    engine.ask("my employer withheld my overtime pay", "peninsular")
    assert "overtime" not in caplog.text
    assert "rest day" not in caplog.text and "EA1955" not in caplog.text
    assert "answered" in caplog.text and "peninsular" in caplog.text


# Follow-up questions (plan 2026-11-30, Section 8)

def _turn(question="How many days of annual leave do I get?"):
    from src.generation.condense import Turn
    return Turn(question=question, answer="Eight, twelve or sixteen days [1].",
                citations=("[1] Employment Act 1955, s. 60E(1)",))


def test_no_history_is_the_single_turn_path():
    """Without history nothing is resolved and the answerer's resolver is never called."""
    answerer = FakeAnswerer()
    engine, retriever, _ = engine_with([answerer])
    answer = engine.ask("rest day", "sabah")
    assert retriever.seen == [("rest day", "sabah", "hybrid_rerank", True)]
    assert answerer.resolved == [] and answer.interpreted_as is None and answer.query == "rest day"


def test_a_rewritten_follow_up_is_searched_and_shown():
    from src.generation.condense import Resolution
    rewritten = "How many days of annual leave do I get if I have worked for 6 years?"
    answerer = FakeAnswerer(resolution=Resolution("rewrite", rewritten))
    engine, retriever, _ = engine_with([answerer])
    answer = engine.ask("What if I've worked 6 years?", "peninsular", [_turn()])
    assert retriever.seen == [(rewritten, "peninsular", "hybrid_rerank", True)]
    assert answerer.resolved == [("What if I've worked 6 years?", [_turn()])]
    assert answer.query == "What if I've worked 6 years?" and answer.interpreted_as == rewritten


def test_a_kept_follow_up_searches_the_exact_question():
    engine, retriever, _ = engine_with([FakeAnswerer()])
    answer = engine.ask("Can my employer deduct money for uniforms?", "peninsular", [_turn()])
    assert retriever.seen[0][0] == "Can my employer deduct money for uniforms?" and answer.interpreted_as is None


def test_an_unclear_follow_up_is_not_searched_or_guessed():
    from src.generation.condense import Resolution
    engine, retriever, _ = engine_with([FakeAnswerer(resolution=Resolution("unclear", "Explain the second one"))])
    answer = engine.ask("Explain the second one", "peninsular", [_turn()])
    assert retriever.calls == 0
    assert answer.status == "abstained" and answer.abstention.reason == "unclear_follow_up"
    assert "complete question" in answer.abstention.message and answer.citations == []


def test_a_non_english_follow_up_is_stopped_before_resolution():
    answerer = FakeAnswerer()
    engine, _, _ = engine_with([answerer])
    answer = engine.ask("Berapa hari cuti sakit?", "sabah", [_turn()])
    assert answerer.resolved == [] and answer.abstention.reason == "language"


def test_logs_never_contain_history_or_the_rewrite(caplog):
    from src.generation.condense import Resolution
    caplog.set_level(logging.DEBUG, logger="getright.api")
    engine, _, _ = engine_with([FakeAnswerer(resolution=Resolution("rewrite", "annual leave after six years"))])
    engine.ask("what if six years", "peninsular", [_turn("How many days of annual leave?")])
    assert "annual leave" not in caplog.text and "six years" not in caplog.text
    assert "decision=rewrite" in caplog.text


# Query understanding for every question (plan 2026-12-01, Section 7)

def _understanding(answerer):
    engine, retriever, built = engine_with([answerer])
    engine.config = {**engine.config, "api": {**engine.config["api"], "query_understanding": True}}
    return engine, retriever


def test_with_understanding_on_a_first_question_is_understood_and_both_texts_reach_generation():
    from src.generation.condense import Resolution
    answerer = FakeAnswerer(resolution=Resolution("rewrite", "Can my employer make deductions from my wages?"))
    engine, retriever = _understanding(answerer)
    answer = engine.ask("can my emplyer cut my salery", "peninsular")
    assert answerer.resolved == [("can my emplyer cut my salery", [])]
    assert retriever.seen[0][0] == "Can my employer make deductions from my wages?"
    assert answerer.originals == ["can my emplyer cut my salery"]
    assert answer.query == "can my emplyer cut my salery" and answer.interpreted_as == "Can my employer make deductions from my wages?"


def test_with_understanding_on_a_failed_call_on_a_first_question_searches_the_users_text():
    from src.generation.llm import GeneratorError

    class Failing(FakeAnswerer):
        def resolve(self, question, turns):
            raise GeneratorError("the generator returned HTTP 500")

    engine, retriever = _understanding(Failing())
    answer = engine.ask("mc how many days", "peninsular")
    assert retriever.seen[0][0] == "mc how many days" and answer.interpreted_as is None


def test_with_understanding_on_a_failed_call_on_a_follow_up_still_fails():
    """A context-dependent question is never searched on a guess: the error reaches the user."""
    from src.generation.llm import GeneratorError

    class Failing(FakeAnswerer):
        def resolve(self, question, turns):
            raise GeneratorError("the generator returned HTTP 500")

    engine, retriever = _understanding(Failing())
    with pytest.raises(GeneratorError):
        engine.ask("Is it paid?", "peninsular", [_turn()])
    assert retriever.calls == 0


def test_with_understanding_on_the_language_gate_still_comes_first():
    answerer = FakeAnswerer()
    engine, _ = _understanding(answerer)
    assert engine.ask("Berapa hari cuti sakit?", "sabah").abstention.reason == "language"
    assert answerer.resolved == []


# Clarification (plan docs/plans/2026-12-01-recovery-suggestions.md)

DEDUCT, REDUCE = "Can my employer make deductions from my wages?", "Can my employer reduce my wages?"


def test_a_materially_ambiguous_question_gets_options_and_no_search():
    from src.generation.condense import Resolution
    answerer = FakeAnswerer(resolution=Resolution("clarify", "cut my salery", (DEDUCT, REDUCE)))
    engine, retriever = _understanding(answerer)
    answer = engine.ask("cut my salery", "peninsular")
    assert retriever.calls == 0 and answerer.originals == []
    assert answer.status == "abstained" and answer.abstention.reason == "clarify"
    assert answer.follow_up_questions == [DEDUCT, REDUCE]


def test_a_low_score_decline_is_final_no_retry():
    """Recovery was removed (author 2026-12-02): one search, then an honest decline."""
    engine, retriever = _understanding(FakeAnswerer())
    answer = engine.ask("NOMATCH question", "peninsular")
    assert retriever.calls == 1 and answer.abstention.reason == "low_score"


# Translation of questions the language gate stops (plan docs/plans/2026-12-06-translation-layer.md)

ENGLISH = "How many days of sick leave do I get?"


def _translating(answerer, understand=True):
    engine, retriever, _ = engine_with([answerer])
    engine.config = {**engine.config, "api": {**engine.config["api"], "translation": True,
                                              "query_understanding": understand}}
    return engine, retriever


def test_an_english_question_is_never_translated():
    answerer = FakeAnswerer(translation=ENGLISH)
    engine, retriever = _translating(answerer)
    engine.ask("sick leave days", "peninsular")
    assert answerer.translated == [] and retriever.seen[0][0] == "sick leave days"


def test_a_stopped_question_is_translated_understood_searched_and_shown_in_english():
    answerer = FakeAnswerer(translation=ENGLISH)
    engine, retriever = _translating(answerer)
    answer = engine.ask("Berapa hari cuti sakit?", "sabah")
    assert answerer.translated == ["Berapa hari cuti sakit?"]
    assert answerer.resolved == [(ENGLISH, [])]
    assert retriever.seen[0][0] == ENGLISH
    assert answerer.originals == [ENGLISH]  # the answer model never sees the Malay text
    assert answer.status == "answered" and answer.query == "Berapa hari cuti sakit?" and answer.interpreted_as == ENGLISH


def test_a_translated_question_that_the_resolver_rewrites_shows_the_rewrite():
    from src.generation.condense import Resolution
    rewrite = "How many days of paid sick leave is an employee entitled to?"
    answerer = FakeAnswerer(translation=ENGLISH, resolution=Resolution("rewrite", rewrite))
    engine, retriever = _translating(answerer)
    answer = engine.ask("Berapa hari cuti sakit?", "sabah")
    assert retriever.seen[0][0] == rewrite and answerer.originals == [ENGLISH] and answer.interpreted_as == rewrite


def test_with_understanding_off_a_translation_is_searched_as_is():
    answerer = FakeAnswerer(translation=ENGLISH)
    engine, retriever = _translating(answerer, understand=False)
    answer = engine.ask("Berapa hari cuti sakit?", "sabah")
    assert answerer.resolved == [] and retriever.seen[0][0] == ENGLISH and answer.interpreted_as == ENGLISH


def test_a_refused_translation_gives_the_language_decline_and_no_search_of_a_guess():
    answerer = FakeAnswerer(translation=None)  # the check refused it (Malay left in, empty)
    engine, retriever = _translating(answerer)
    answer = engine.ask("Berapa hari cuti sakit?", "sabah")
    assert answerer.translated == ["Berapa hari cuti sakit?"] and answerer.resolved == []
    assert answer.abstention.reason == "language" and answer.interpreted_as is None


def test_a_failed_translation_call_gives_the_language_decline():
    class Failing(FakeAnswerer):
        def translate(self, question):
            raise GeneratorError("the generator returned HTTP 500")

    answerer = Failing()
    engine, _ = _translating(answerer)
    answer = engine.ask("Berapa hari cuti sakit?", "sabah")
    assert answer.abstention.reason == "language" and answerer.resolved == []


def test_an_expired_session_during_translation_drops_the_answerer():
    class Expired(FakeAnswerer):
        def translate(self, question):
            raise SessionExpired("login page")

    engine, _ = _translating(Expired())
    with pytest.raises(SessionExpired):
        engine.ask("Berapa hari cuti sakit?", "sabah")
    assert engine._answerer is None


def test_with_translation_off_a_stopped_question_is_declined_untranslated():
    answerer = FakeAnswerer(translation=ENGLISH)
    engine, _, _ = engine_with([answerer])
    assert engine.ask("Berapa hari cuti sakit?", "sabah").abstention.reason == "language"
    assert answerer.translated == []


def test_a_non_english_follow_up_is_translated_then_resolved_with_its_history():
    answerer = FakeAnswerer(translation="Is it paid?")
    engine, retriever = _translating(answerer)
    engine.ask("Berapa dibayar?", "sabah", [_turn()])
    assert answerer.translated == ["Berapa dibayar?"] and answerer.resolved == [("Is it paid?", [_turn()])]


def test_logs_never_contain_the_translation(caplog):
    caplog.set_level(logging.DEBUG, logger="getright.api")
    engine, _ = _translating(FakeAnswerer(translation=ENGLISH))
    engine.ask("Berapa hari cuti sakit?", "sabah")
    assert "sick leave" not in caplog.text and "cuti" not in caplog.text and "translation=ok" in caplog.text


# Start-up warm-up (Engine.from_config, since 2026-10-28): one retrieval before the server accepts requests.
def _engine_from_config(monkeypatch, tmp_path, retriever):
    import yaml

    from src.api.engine import Engine
    from src.generation.answer import Answerer
    from src.retrieval.pipeline import Retriever

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    monkeypatch.setattr(Retriever, "from_config", classmethod(lambda cls, config_path: retriever))

    def no_generator(cls, config_path):
        raise AssertionError("the warm-up must not build the generator (no DeepSeek call)")

    monkeypatch.setattr(Answerer, "from_config", classmethod(no_generator))
    return Engine.from_config(path)


def test_start_up_warms_the_models_once_without_the_generator(monkeypatch, tmp_path):
    from src.api.engine import WARM_UP_QUERY
    from tests.unit.api_fakes import FakeRetriever

    retriever = FakeRetriever()
    engine = _engine_from_config(monkeypatch, tmp_path, retriever)
    assert retriever.seen == [(WARM_UP_QUERY, None, "hybrid_rerank", True)]  # bge-m3 and the reranker, once
    assert engine._answerer is None  # nothing was sent to DeepSeek

    assert not engine.retrieve("rest day", "sabah").abstained  # normal requests work afterwards
    assert retriever.calls == 2


def test_a_failed_warm_up_stops_start_up(monkeypatch, tmp_path):
    from tests.unit.api_fakes import FakeRetriever

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        _engine_from_config(monkeypatch, tmp_path, FakeRetriever(error=RuntimeError("CUDA out of memory")))
