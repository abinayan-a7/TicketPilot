"""Offline tests for the built-in Web UI, presets, Instant Demo Replay, daily quota, BYOK, and public batch cap.

Run just these:  pytest tests/test_public_ui.py -v
"""
import json

from fakes import FakeLLM, text_reply, tool_replies, tool_reply
from fastapi.testclient import TestClient

from ticketpilot.api import create_app
from ticketpilot.demo_presets import DEMO_PRESETS
from ticketpilot.guardrails import DailyQuotaTracker, SlidingWindowRateLimiter
from ticketpilot.trace import RequestLogger


def _make_public_client(
    tmp_path,
    *,
    llm_factory=None,
    byok_llm_factory=None,
    daily_limit: int = 0,
    max_requests: int = 30,
    max_batch_size: int = 3,
):
    log_path = tmp_path / "requests.jsonl"
    app = create_app(
        llm_factory=llm_factory or (lambda: FakeLLM([])),
        byok_llm_factory=byok_llm_factory,
        request_logger=RequestLogger(log_path),
        rate_limiter=SlidingWindowRateLimiter(max_requests=max_requests, window_seconds=60.0),
        daily_quota=DailyQuotaTracker(daily_limit=daily_limit),
        max_batch_size=max_batch_size,
    )
    return TestClient(app), log_path


def test_root_serves_builtin_workbench_html_and_static_assets(tmp_path):
    client, _ = _make_public_client(tmp_path)

    root = client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers["content-type"]
    assert "TicketPilot" in root.text
    assert "/static/app.js" in root.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "text/css" in css.headers["content-type"]

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "X-LLM-API-Key" in js.text


def test_presets_endpoint_returns_six_presets_and_never_exposes_api_key(tmp_path, monkeypatch):
    secret = "SUPER-SECRET-TEST-KEY-98765"
    monkeypatch.setenv("LLM_API_KEY", secret)
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1/")
    monkeypatch.setenv("LLM_MODEL", "gemini-test-model")

    client, _ = _make_public_client(tmp_path, daily_limit=100, max_batch_size=3)
    resp = client.get("/api/presets")
    assert resp.status_code == 200
    assert secret not in resp.text

    data = resp.json()
    assert len(data["presets"]) == 6
    assert len(data["batch_preset"]) == 2
    assert data["runtime"]["daily_quota"]["limit"] == 100
    assert data["runtime"]["daily_quota"]["remaining"] == 100
    assert data["runtime"]["max_batch_size"] == 3


def test_instant_demo_replay_returns_preset_without_calling_llm_or_quota(tmp_path):
    called = {"count": 0}

    def should_not_be_called():
        called["count"] += 1
        raise AssertionError("LLM must not be invoked during Instant Demo Replay")

    client, log_path = _make_public_client(tmp_path, llm_factory=should_not_be_called, daily_limit=1)
    preset_payload = DEMO_PRESETS[0]["payload"]

    resp = client.post("/triage?mode=replay", json=preset_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["demo_replay"] is True
    assert data["auth_mode"] == "replay"
    assert data["category"] == "quality"
    assert "refund_policy.txt#chunk-1" in data["cited_chunks"]
    assert len(data["policy_chunks_retrieved"]) >= 1
    assert data["policy_chunks_retrieved"][0]["text"]
    assert called["count"] == 0

    # Shared daily quota must remain untouched
    health = client.get("/health").json()
    assert health["daily_quota"]["used"] == 0
    assert health["daily_quota"]["remaining"] == 1

    # Replay request is still logged
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["endpoint"] == "/triage?mode=replay"


def test_instant_demo_replay_returns_404_for_custom_unmatched_ticket(tmp_path):
    client, _ = _make_public_client(tmp_path)
    resp = client.post(
        "/triage?mode=replay",
        json={"subject": "Custom unique question", "body": "Something not in presets."},
    )
    assert resp.status_code == 404
    assert resp.json()["error"] == "replay_not_available"


def test_daily_quota_enforced_for_shared_key_and_bypassed_by_byok_without_logging_secret(tmp_path):
    byok_keys_seen: list[str] = []

    def make_shared():
        return FakeLLM(
            [
                tool_replies(
                    [
                        ("classify_ticket_category", {"text": "Vessel ETA for SO-10421"}, "c1"),
                        ("lookup_order_status", {"order_id": "SO-10421"}, "c2"),
                    ]
                ),
                text_reply("Shared-key reply: SO-10421 is shipped."),
            ]
        )

    def make_byok(api_key: str):
        byok_keys_seen.append(api_key)
        return FakeLLM(
            [
                tool_reply("classify_ticket_category", {"text": "Vessel ETA for SO-10421"}),
                text_reply("BYOK reply: SO-10421 is shipped."),
            ]
        )

    client, log_path = _make_public_client(
        tmp_path,
        llm_factory=make_shared,
        byok_llm_factory=make_byok,
        daily_limit=1,
    )
    payload = {"order_id": "SO-10421", "subject": "Vessel ETA for SO-10421", "body": "Shipping status?"}

    # 1st shared-key request succeeds and exhausts daily_limit=1
    r1 = client.post("/triage", json=payload)
    assert r1.status_code == 200
    assert r1.json()["auth_mode"] == "server"

    # 2nd shared-key request hits 429 daily_quota_exceeded
    r2 = client.post("/triage", json=payload)
    assert r2.status_code == 429
    assert r2.json()["error"] == "daily_quota_exceeded"
    assert r2.json()["daily_quota"]["remaining"] == 0

    # 3rd request with caller's own X-LLM-API-Key bypasses shared daily cap!
    byok_secret = "test-byok-secret-token-12345"
    r3 = client.post("/triage", json=payload, headers={"X-LLM-API-Key": byok_secret})
    assert r3.status_code == 200
    assert r3.json()["auth_mode"] == "byok"
    assert byok_keys_seen == [byok_secret]

    # Security boundary: BYOK secret must NEVER appear in response or request log!
    assert byok_secret not in r3.text
    assert byok_secret not in log_path.read_text(encoding="utf-8")


def test_public_batch_size_cap_rejects_oversized_batches(tmp_path):
    client, _ = _make_public_client(tmp_path, max_batch_size=2)
    tickets = [
        {"subject": f"ETA SO-1042{i}", "body": "Shipping status?"}
        for i in range(3)
    ]
    resp = client.post("/triage/batch", json={"tickets": tickets})
    assert resp.status_code == 422
    data = resp.json()
    assert data["error"] == "validation_error"
    assert "capped at 2" in data["detail"][0]["msg"]
