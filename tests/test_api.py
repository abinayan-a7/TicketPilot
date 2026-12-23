"""Offline tests for the Week 4 FastAPI endpoints (/health, /triage, /triage/batch).

Run just these:  pytest tests/test_api.py -v
"""
import json

import httpx
import pytest
from fakes import FakeEmbedder, FakeLLM, text_reply, tool_replies, tool_reply
from fastapi.testclient import TestClient
from openai import APIError, APITimeoutError, RateLimitError

from ticketpilot.api import create_app
from ticketpilot.guardrails import SlidingWindowRateLimiter
from ticketpilot.llm import LLMConfigError
from ticketpilot.rag import PolicyIndex
from ticketpilot.tools import set_policy_index
from ticketpilot.trace import RequestLogger


def _make_client(llm_factory, tmp_path, *, max_requests: int = 30):
    log_path = tmp_path / "requests.jsonl"
    app = create_app(
        llm_factory=llm_factory,
        request_logger=RequestLogger(log_path),
        rate_limiter=SlidingWindowRateLimiter(max_requests=max_requests, window_seconds=60.0),
    )
    return TestClient(app), log_path


def test_health_endpoint(tmp_path):
    client, _ = _make_client(lambda: FakeLLM([]), tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_triage_happy_path_and_request_logging(tmp_path):
    idx = PolicyIndex(embedder=FakeEmbedder(), cache_path=tmp_path / "emb.json")
    set_policy_index(idx)
    try:
        llm = FakeLLM(
            [
                tool_replies(
                    [
                        ("classify_ticket_category", {"text": "Vessel ETA for SO-10421"}, "c1"),
                        ("lookup_order_status", {"order_id": "SO-10421"}, "c2"),
                    ]
                ),
                text_reply("Order SO-10421 is shipped via Maersk (MSKU4829137), ETA 2026-12-02."),
            ]
        )
        client, log_path = _make_client(lambda: llm, tmp_path)
        resp = client.post(
            "/triage",
            json={
                "ticket_id": "API-T1",
                "customer_email": "procurement@blowpack.example",
                "order_id": "SO-10421",
                "subject": "Vessel ETA for SO-10421",
                "body": "Can you confirm shipping status and ETA for SO-10421?",
            },
        )
    finally:
        set_policy_index(None)

    assert resp.status_code == 200
    body = resp.json()
    assert body["ticket_id"] == "API-T1"
    assert body["category"] == "shipping"
    assert body["tools_called"] == ["classify_ticket_category", "lookup_order_status"]
    assert body["escalated"] is False
    assert body["guardrail_triggered"] is False
    assert body["latency_ms"] >= 0
    assert "MSKU4829137" in body["draft_reply"]

    # Confirm JSONL request log entry was written
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["ticket_id"] == "API-T1"
    assert records[0]["category"] == "shipping"
    assert records[0]["tools_called"] == ["classify_ticket_category", "lookup_order_status"]
    assert records[0]["status_code"] == 200
    assert records[0]["timestamp"]


@pytest.mark.parametrize(
    "payload",
    [
        {"subject": "", "body": "Valid body"},
        {"subject": "   ", "body": "Valid body"},
        {"subject": "Valid subject", "body": ""},
        {"subject": "Valid subject", "body": "   \n\t  "},
        {"subject": "Only subject"},
        {"subject": "Valid subject", "body": "Valid body", "customer_email": "not-an-email"},
    ],
)
def test_triage_rejects_malformed_requests_with_clean_422(payload, tmp_path):
    client, log_path = _make_client(lambda: FakeLLM([]), tmp_path)
    resp = client.post("/triage", json=payload)
    assert resp.status_code == 422
    data = resp.json()
    assert data["error"] == "validation_error"
    assert isinstance(data["detail"], list) and len(data["detail"]) >= 1
    assert log_path.exists()


def test_triage_low_confidence_guardrail_escalates_over_http(tmp_path):
    llm = FakeLLM(
        [
            tool_reply("classify_ticket_category", {"text": "Following up on last Tuesday"}),
            text_reply("Yes, proceed as usual."),
        ]
    )
    client, _ = _make_client(lambda: llm, tmp_path)
    resp = client.post(
        "/triage",
        json={
            "subject": "Following up on last Tuesday",
            "body": "Are we all set with the usual arrangement?",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ticket_id"].startswith("API-")
    assert data["escalated"] is True
    assert data["guardrail_triggered"] is True
    assert "low_category_confidence" in data["guardrail_reasons"]
    assert "proceed as usual" not in data["draft_reply"].lower()


class _RaisingLLM:
    def __init__(self, exc: Exception):
        self.exc = exc

    def chat(self, messages, tools):
        raise self.exc


def _dummy_httpx_request() -> httpx.Request:
    return httpx.Request("POST", "https://example.invalid/v1/chat/completions")


@pytest.mark.parametrize(
    "exc,expected_status,expected_error",
    [
        (LLMConfigError("Missing LLM_API_KEY"), 503, "llm_not_configured"),
        (APITimeoutError(request=_dummy_httpx_request()), 504, "upstream_timeout"),
        (
            RateLimitError(
                message="429",
                response=httpx.Response(429, request=_dummy_httpx_request()),
                body=None,
            ),
            429,
            "upstream_rate_limited",
        ),
        (
            APIError(message="upstream failure", request=_dummy_httpx_request(), body=None),
            502,
            "upstream_llm_error",
        ),
        (RuntimeError("sensitive internal traceback detail"), 503, "triage_failed"),
    ],
)
def test_triage_maps_runtime_errors_to_safe_json_responses(exc, expected_status, expected_error, tmp_path):
    client, log_path = _make_client(lambda: _RaisingLLM(exc), tmp_path)
    resp = client.post("/triage", json={"subject": "Status of SO-10421", "body": "Where is SO-10421?"})
    assert resp.status_code == expected_status
    data = resp.json()
    assert data["error"] == expected_error
    assert "sensitive internal traceback detail" not in data["detail"]

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert records[0]["status_code"] == expected_status
    assert expected_error in (records[0]["error"] or "")


def test_triage_rate_limiting_returns_429_with_retry_after(tmp_path):
    def make_llm():
        return FakeLLM(
            [
                tool_reply("classify_ticket_category", {"text": "Shipping status for SO-10421"}),
                text_reply("Shipped."),
            ]
        )

    client, _ = _make_client(make_llm, tmp_path, max_requests=2)
    payload = {"subject": "Shipping status for SO-10421", "body": "Where is SO-10421?"}

    assert client.post("/triage", json=payload).status_code == 200
    assert client.post("/triage", json=payload).status_code == 200

    blocked = client.post("/triage", json=payload)
    assert blocked.status_code == 429
    assert blocked.json()["error"] == "rate_limit_exceeded"
    assert int(blocked.headers["retry-after"]) >= 1


def test_triage_batch_returns_timings_and_isolates_per_ticket_errors(tmp_path):
    calls = {"n": 0}

    def factory():
        calls["n"] += 1
        if calls["n"] == 2:
            return _RaisingLLM(APITimeoutError(request=_dummy_httpx_request()))
        return FakeLLM(
            [
                tool_replies(
                    [
                        ("classify_ticket_category", {"text": "Shipping status for SO-10421"}, "c1"),
                        ("lookup_order_status", {"order_id": "SO-10421"}, "c2"),
                    ]
                ),
                text_reply("SO-10421 is shipped."),
            ]
        )

    client, log_path = _make_client(factory, tmp_path)
    resp = client.post(
        "/triage/batch",
        json={
            "tickets": [
                {"ticket_id": "B-1", "order_id": "SO-10421", "subject": "ETA SO-10421", "body": "Shipping status?"},
                {"ticket_id": "B-2", "order_id": "SO-10422", "subject": "ETA SO-10422", "body": "Shipping status?"},
            ]
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_tickets"] == 2
    assert data["succeeded"] == 1
    assert data["failed"] == 1
    assert data["total_latency_ms"] >= 0
    assert data["results"][0]["ok"] is True
    assert data["results"][0]["result"]["category"] == "shipping"
    assert data["results"][1]["ok"] is False
    assert data["results"][1]["error"]["error"] == "upstream_timeout"

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert [r["ticket_id"] for r in records] == ["B-1", "B-2"]


def test_triage_batch_rejects_empty_ticket_list(tmp_path):
    client, _ = _make_client(lambda: FakeLLM([]), tmp_path)
    resp = client.post("/triage/batch", json={"tickets": []})
    assert resp.status_code == 422
    assert resp.json()["error"] == "validation_error"
