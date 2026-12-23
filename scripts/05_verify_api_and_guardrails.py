"""Week 4 live verification script: FastAPI /triage, validation, guardrails, /triage/batch, and request log.

Run:
    python scripts/05_verify_api_and_guardrails.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from ticketpilot.api import create_app
from ticketpilot.trace import RequestLogger


def main() -> int:
    log_path = Path("logs/requests.jsonl")
    before_lines = len(log_path.read_text(encoding="utf-8").splitlines()) if log_path.exists() else 0

    app = create_app(request_logger=RequestLogger(log_path))
    client = TestClient(app)

    print("1) GET /health")
    health = client.get("/health")
    print(f"   status={health.status_code} body={health.json()}")

    print("\n2) POST /triage — malformed empty body (input validation)")
    bad = client.post("/triage", json={"subject": "   ", "body": ""})
    print(f"   status={bad.status_code} body={json.dumps(bad.json())}")

    print("\n3) POST /triage — real policy + CoA ticket (SO-10423)")
    good = client.post(
        "/triage",
        json={
            "ticket_id": "LIVE-001",
            "customer_email": "supply@ceylonbottling.example",
            "order_id": "SO-10423",
            "subject": "Torn jumbo bags and moisture claim on SO-10423",
            "body": "Two jumbo bags arrived with torn liners. Are we within the claim window, what evidence is required, and what was the CoA moisture reading?",
        },
    )
    good_data = good.json()
    print(
        f"   status={good.status_code} category={good_data['category']} "
        f"tools={good_data['tools_called']} cited={good_data['cited_chunks']} "
        f"escalated={good_data['escalated']} latency_ms={good_data['latency_ms']}"
    )

    time.sleep(2.0)

    print("\n4) POST /triage — vague low-confidence ticket (guardrail escalation)")
    vague = client.post(
        "/triage",
        json={
            "ticket_id": "LIVE-002",
            "subject": "Following up on last Tuesday",
            "body": "Hi there, just checking in on what we spoke about last Tuesday — are we all set?",
        },
    )
    vague_data = vague.json()
    print(
        f"   status={vague.status_code} category={vague_data['category']} ({vague_data['category_confidence']}) "
        f"escalated={vague_data['escalated']} team={vague_data['escalation_team']} "
        f"guardrail={vague_data['guardrail_triggered']} reasons={vague_data['guardrail_reasons']}"
    )
    print(f"   reply={vague_data['draft_reply']}")

    time.sleep(2.0)

    print("\n5) POST /triage/batch — 2 tickets with per-ticket and total latency")
    batch = client.post(
        "/triage/batch",
        json={
            "tickets": [
                {
                    "ticket_id": "BATCH-001",
                    "order_id": "SO-10421",
                    "subject": "Vessel ETA for SO-10421",
                    "body": "Please confirm current shipping status and ETA for order SO-10421.",
                },
                {
                    "ticket_id": "BATCH-002",
                    "order_id": "SO-10426",
                    "subject": "Refund status on cancelled order SO-10426",
                    "body": "Can we submit a refund claim on cancelled order SO-10426?",
                },
            ]
        },
    )
    batch_data = batch.json()
    print(
        f"   status={batch.status_code} succeeded={batch_data['succeeded']}/{batch_data['total_tickets']} "
        f"total_latency_ms={batch_data['total_latency_ms']}"
    )
    for item in batch_data["results"]:
        cat = item["result"]["category"] if item["result"] else None
        print(f"   - {item['ticket_id']}: ok={item['ok']} category={cat} latency_ms={item['latency_ms']}")

    print(f"\n6) Newest entries logged in {log_path}:")
    all_lines = log_path.read_text(encoding="utf-8").splitlines()
    for line in all_lines[before_lines:]:
        rec = json.loads(line)
        print(
            f"   - {rec['timestamp']} | {rec['endpoint']} | {rec['ticket_id']} | "
            f"HTTP {rec['status_code']} | cat={rec['category']} | tools={rec['tools_called']} | "
            f"esc={rec['escalated']} | {rec['latency_ms']}ms | err={rec['error']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
