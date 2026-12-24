"""Tests for the stage stream (src/api/stream.py and POST /api/ask/stream), on fakes."""
import json
import logging

from fastapi.testclient import TestClient

from src.api.app import PUBLIC_MESSAGES, create_app
from src.generation.llm import SessionExpired
from tests.unit.api_fakes import FakeAnswerer, engine_with


def _client(answerers=None):
    return TestClient(create_app(engine_with(answerers)[0]))


def parse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def _stream(client, body):
    r = client.post("/api/ask/stream", json=body)
    return r, parse(r.text)


def test_answered_event_order():
    r, events = _stream(_client(), {"query": "rest day", "region": "peninsular"})
    assert r.status_code == 200
    assert [e for e, _ in events] == ["stage", "stage", "retrieval", "stage", "answer"]
    assert [d for e, d in events if e == "stage"] == [
        {"stage": "understanding"}, {"stage": "retrieving"}, {"stage": "generating"}]
    assert events[2][1] == {"abstained": False, "abstain_reason": None,
                            "jurisdictions_found": ["Peninsular Malaysia and Labuan"], "multiple_jurisdictions": False}


def test_answer_event_equals_json_endpoint():
    client = _client()
    body = {"query": "rest day", "region": "peninsular"}
    _, events = _stream(client, body)
    assert events[-1][1] == client.post("/api/ask", json=body).json()


def test_abstained_skips_generating():
    _, events = _stream(_client(), {"query": "Berapa hari cuti bersalin?"})
    assert [e for e, _ in events] == ["stage", "stage", "retrieval", "answer"]
    assert events[2][1]["abstained"] is True and events[2][1]["abstain_reason"] == "language"
    assert events[-1][1]["status"] == "abstained"


def test_generator_failure_mid_stream():
    r, events = _stream(_client([FakeAnswerer(error=SessionExpired("cookie expired, edit .env"))]), {"query": "q"})
    assert r.status_code == 200
    assert [e for e, _ in events] == ["stage", "stage", "retrieval", "stage", "error"]
    assert events[-1][1] == {"code": "generator_unavailable", "message": PUBLIC_MESSAGES["generator_unavailable"]}
    assert "cookie" not in r.text


def test_unexpected_error_mid_stream():
    r, events = _stream(_client([FakeAnswerer(error=RuntimeError("boom at /secret/path"))]), {"query": "q"})
    assert events[-1] == ("error", {"code": "internal_error", "message": PUBLIC_MESSAGES["internal_error"]})
    assert "secret" not in r.text


def test_stream_validation_422():
    assert _client().post("/api/ask/stream", json={"query": "  "}).status_code == 422


def test_stream_content_type():
    r = _client().post("/api/ask/stream", json={"query": "q"})
    assert "text/event-stream" in r.headers["content-type"] and r.headers["cache-control"] == "no-cache"


def test_unexpected_error_log_has_no_answer_text(caplog):
    caplog.set_level(logging.DEBUG)
    error = ValueError("1 validation error, input_value='my employer withheld my overtime pay'")
    _stream(_client([FakeAnswerer(error=error)]), {"query": "my employer withheld my overtime pay"})
    assert "overtime" not in caplog.text and "ValueError" in caplog.text


def test_unclear_follow_up_stream_skips_generating():
    from src.generation.condense import Resolution
    client = _client([FakeAnswerer(resolution=Resolution("unclear", "the second one?"))])
    _, events = _stream(client, {"query": "the second one?", "region": "peninsular", "history": [{"question": "q"}]})
    assert [e for e, _ in events] == ["stage", "retrieval", "answer"]
    assert events[0][1] == {"stage": "understanding"}  # nothing searched, so no retrieving stage
    assert events[1][1]["abstain_reason"] == "unclear_follow_up"
    assert events[2][1]["abstention"]["reason"] == "unclear_follow_up"


def test_clarify_stream_offers_options_and_skips_generating():
    from src.generation.condense import Resolution
    options = ("Can my employer make deductions from my wages?", "Can my employer reduce my wages?")
    client = _client([FakeAnswerer(resolution=Resolution("clarify", "cut my salery", options))])
    _, events = _stream(client, {"query": "cut my salery", "region": "peninsular",
                                 "history": [{"question": "q"}]})
    assert [e for e, _ in events] == ["stage", "retrieval", "answer"]
    assert events[1][1]["abstain_reason"] == "clarify"
    assert events[2][1]["follow_up_questions"] == list(options)


def test_rewritten_follow_up_stream_answer_carries_the_interpretation():
    from src.generation.condense import Resolution
    client = _client([FakeAnswerer(resolution=Resolution("rewrite", "rest day after six years"))])
    _, events = _stream(client, {"query": "and six years?", "region": "peninsular", "history": [{"question": "rest day"}]})
    assert [e for e, _ in events] == ["stage", "stage", "retrieval", "stage", "answer"]
    assert events[-1][1]["interpreted_as"] == "rest day after six years" and events[-1][1]["query"] == "and six years?"
