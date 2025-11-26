from __future__ import annotations

from types import SimpleNamespace

import pytest

from ocr_invoice.llm import (
    MODEL_DECOMMISSION_FALLBACKS,
    RetryEvent,
    _resolve_decommissioned_model,
    extract_fields_with_litellm,
    parse_structured_json_response,
)


def _fake_error(message: str):
    return SimpleNamespace(__str__=lambda self: message)


def test_resolve_decommissioned_model_prefers_reported_name():
    message = "The model `groq/llama-3.1-70b-versatile` has been decommissioned"
    err = _fake_error(message)
    fallback = _resolve_decommissioned_model("groq/llama-3.1-70b-versatile", err)
    assert fallback == MODEL_DECOMMISSION_FALLBACKS["groq/llama-3.1-70b-versatile"]


def test_resolve_decommissioned_model_handles_missing_prefix():
    message = "The model `llama3-70b-8192` has been decommissioned"
    err = _fake_error(message)
    fallback = _resolve_decommissioned_model("llama3-70b-8192", err)
    assert fallback == MODEL_DECOMMISSION_FALLBACKS["llama3-70b-8192"]


def test_resolve_decommissioned_model_returns_none_when_unknown():
    message = "The model `unknown-model` has been decommissioned"
    err = _fake_error(message)
    assert _resolve_decommissioned_model("unknown-model", err) is None


def test_parse_structured_json_response_exposes_full_raw_response():
    trailing_marker = "TRAILING_MARKER_987"
    gibberish = "not json " + ("x" * 250) + trailing_marker
    with pytest.raises(ValueError) as excinfo:
        parse_structured_json_response(gibberish)
    message = str(excinfo.value)
    assert "LLM did not return JSON." in message
    assert trailing_marker in message
    assert gibberish.strip() in message


def test_extract_fields_requires_json_object(monkeypatch: pytest.MonkeyPatch):
    def fake_completion(*args, **kwargs):
        return {"choices": [{"message": {"content": "[1, 2, 3]"}}]}

    monkeypatch.setattr("ocr_invoice.llm.completion", fake_completion)
    with pytest.raises(ValueError):
        extract_fields_with_litellm("pages", "model", prompt="prompt")


def test_extract_fields_retries_rate_limit(monkeypatch: pytest.MonkeyPatch):
    class FakeRateLimitError(Exception):
        pass

    responses = [
        FakeRateLimitError("Please try again in 1.5s."),
        {"choices": [{"message": {"content": '{"Zahlungsempfänger": "Clinic", "IBAN": "DE00 0000 0000 0000 0000 00", "Betrag": "0.00", "Datum der Rechnung": "00.00.00", "Verwendungszweck": "unknown", "Grund": "visit", "Ist Rezept": false}'}}]},
    ]

    def fake_completion(*args, **kwargs):
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    sleeps: list[float] = []
    events: list[RetryEvent] = []

    monkeypatch.setattr("ocr_invoice.llm.completion", fake_completion)
    monkeypatch.setattr("ocr_invoice.llm.RateLimitError", FakeRateLimitError)
    monkeypatch.setattr("ocr_invoice.llm.time.sleep", lambda seconds: sleeps.append(seconds))

    result = extract_fields_with_litellm(
        "pages",
        "model",
        prompt="prompt",
        retry_callback=lambda event: events.append(event),
    )

    assert result["Zahlungsempfänger"] == "Clinic"
    assert sleeps == [1.5]
    assert len(events) == 1
    assert isinstance(events[0], RetryEvent)
    assert events[0].wait_seconds == pytest.approx(1.5)
