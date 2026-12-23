"""
Tests for LLMManagerClass.py. A stand-in answers in place of the server of Anthropic, so they need
no account and no network. The runs with this manager are in test_Report.py.
"""
import json
import logging
import os
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List

import pytest

from osem.AllocationClasses import AllocationBand, AssetClass
from osem.ManagerClass import ManagerCallError, ManagerDecision, ManagerSettings, ManagerSummary

pytest.importorskip("anthropic", minversion="2.25")  # Comes with the extras "llm" and "dev" of pyproject.toml

import anthropic
import httpx2

from osem.LLMManagerClass import FALLBACK_BETA, MAX_RETRIES, TASK, LLMManager, sign_in

SETTINGS = ManagerSettings("claude-opus-5-6", past_years=5, past_decisions=3, character="You are a careful manager.")
WEIGHTS = dict(zip(AssetClass, (0.2, 0.15, 0.6, 0.05)))
SUMMARY = ManagerSummary(
    summary_date=date(2031, 9, 30),
    assets=182.3e6,
    liability_name="Value of the policies",
    liability_value=167.8e6,
    cash_invested=7.7e6,
    risk_free_yield=0.0372,
    new_bond_spread=0.0048,
    weights=WEIGHTS,
    limits={asset_class: AllocationBand(asset_class, 0.001, 1.0) for asset_class in AssetClass},
    returns={date(2031, 9, 30): dict(zip(AssetClass, (0.086, 0.037, 0.033, 0.061)))},
    decisions=[],
)
ANSWER: Dict[str, Any] = {
    "equities": 22.5, "corporate_bonds": 15, "government_bonds": 57.5, "indices": 5, "reason": "Delnice rastejo, ve\u010d tveganja.",
}


def _response(text: str, stop_reason: str = "end_turn") -> httpx2.Response:
    # What the server sends back for one message of the model
    return httpx2.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant", "model": SETTINGS.model,
        "content": [{"type": "text", "text": text}] if text else [],
        "stop_reason": stop_reason, "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 500},
    })


def _error(status: int, message: str) -> httpx2.Response:
    return httpx2.Response(status, json={"type": "error", "error": {"type": "any", "message": message}})


def _manager(server: Callable[[httpx2.Request], httpx2.Response]) -> LLMManager:
    # The real client of the anthropic package, whose requests go to the stand-in
    http_client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(server))
    return LLMManager(SETTINGS, anthropic.Anthropic(api_key="stand-in", http_client=http_client, max_retries=0))


def test_the_model_gets_the_character_the_task_and_the_summary() -> None:
    requests: List[httpx2.Request] = []

    def server(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return _response(json.dumps(ANSWER))

    _manager(server).decide(SUMMARY)

    assert len(requests) == 1
    body = json.loads(requests[0].content)
    assert body["model"] == "claude-opus-5-6"
    assert body["system"] == f"You are a careful manager.\n\n{TASK}"
    # Nothing about the fund is sent besides the summary
    assert body["messages"] == [{"role": "user", "content": SUMMARY.to_text(5, 3)}]
    assert set(body["output_config"]["format"]["schema"]["required"]) == set(ANSWER)
    # Another model of Anthropic answers if this one declines
    assert body["fallbacks"] == "default"
    assert FALLBACK_BETA in requests[0].headers["anthropic-beta"]


def test_the_answer_becomes_a_decision() -> None:
    answer = {**ANSWER, "reason": "Shares fell.\n\nI buy  a few."}

    decision = _manager(lambda request: _response(json.dumps(answer))).decide(SUMMARY)

    # Percent become shares, and the reason fits on one line of Manager_Decisions.csv
    weights = dict(zip(AssetClass, (0.225, 0.15, 0.575, 0.05)))
    assert decision == ManagerDecision(date(2031, 9, 30), weights, "Shares fell. I buy a few.")


def test_every_question_and_answer_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="osem"):
        _manager(lambda request: _response(json.dumps(ANSWER))).decide(SUMMARY)

    for text in ("You are a careful manager.", TASK, SUMMARY.to_text(5, 3), "500 output tokens", ANSWER["reason"]):
        assert text in caplog.text


@pytest.mark.parametrize("text, stop_reason, message", [
    ("", "refusal", "no complete answer. It stopped because of: refusal"),
    (json.dumps(ANSWER), "max_tokens", "no complete answer. It stopped because of: max_tokens"),
    (json.dumps(ANSWER)[:50], "max_tokens", "(?s)cannot be used: .*JSON"),
    (json.dumps({**ANSWER, "equities": 120}), "end_turn", "(?s)cannot be used: .*equities.*less than or equal to 100"),
    (json.dumps({**ANSWER, "indices": -5}), "end_turn", "(?s)cannot be used: .*indices.*greater than or equal to 0"),
])
def test_an_answer_that_cannot_be_used_is_an_error(text: str, stop_reason: str, message: str) -> None:
    with pytest.raises(ManagerCallError, match=message) as error:
        _manager(lambda request: _response(text, stop_reason)).decide(SUMMARY)
    assert "claude-opus-5-6" in str(error.value)


@pytest.mark.parametrize("response, message", [
    (_error(401, "invalid x-api-key"), "account was not accepted. .*ANTHROPIC_API_KEY.* invalid x-api-key"),
    (_error(404, "model: claude-opus-5-6"), "claude-opus-5-6 is not a model that this account can use"),
    (_error(400, "Your credit balance is too low"), "The call to claude-opus-5-6 failed: .*credit balance is too low"),
])
def test_a_rejected_call_is_an_error_that_says_why(response: httpx2.Response, message: str) -> None:
    with pytest.raises(ManagerCallError, match=message):
        _manager(lambda request: response).decide(SUMMARY)


def test_a_call_without_a_connection_is_an_error() -> None:
    def server(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route", request=request)

    with pytest.raises(ManagerCallError, match="The call to claude-opus-5-6 failed: Connection"):
        _manager(server).decide(SUMMARY)


@pytest.fixture
def no_account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A computer without an Anthropic account, also when the tests run on one that has it."""
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)
    # Where the sign-in is saved: below the home folder, or on Windows below APPDATA
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))


@pytest.mark.usefixtures("no_account")
def test_sign_in_needs_an_account() -> None:
    with pytest.raises(ManagerCallError, match="No Anthropic account .*`ant auth login` or .* ANTHROPIC_API_KEY"):
        LLMManager(SETTINGS)


@pytest.mark.usefixtures("no_account")
def test_sign_in_that_cannot_be_read_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_PROFILE", "missing")

    with pytest.raises(ManagerCallError, match="cannot be read. .*ANTHROPIC_API_KEY.*missing"):
        sign_in()


@pytest.mark.usefixtures("no_account")
def test_sign_in_with_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "stand-in")

    client = sign_in()

    # Calls are repeated for longer than usual, as a run cannot go on without its answers
    assert client.api_key == "stand-in"
    assert client.max_retries == MAX_RETRIES
