"""Tiny trace and request loggers: one JSON object per line, plus readable console output."""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class Tracer:
    def __init__(self, path: str | Path | None = None, echo: bool = False):
        self.path = Path(path) if path else None
        self.echo = echo
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **data: Any) -> None:
        record = {"ts": time.time(), "event": event, **data}
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
        if self.echo:
            self._echo(event, data)

    @staticmethod
    def _echo(event: str, data: dict[str, Any]) -> None:
        if event == "user":
            print(f"\nCustomer: {data['content']}")
        elif event == "tool_call":
            print(f"  -> model requests tool: {data['name']}({data['raw_arguments']})")
        elif event == "tool_result":
            print(f"  <- tool returned: {json.dumps(data['result'])}")
        elif event == "warning":
            print(f"  !! WARNING: {data['message']}")
        elif event == "final":
            note = "  [stopped: step limit reached]" if data.get("hit_step_limit") else ""
            print(f"\nTicketPilot: {data['answer']}{note}")


class RequestLogger:
    """Thread-safe JSONL request audit logger for the FastAPI endpoints."""

    def __init__(self, path: str | Path | None = "logs/requests.jsonl"):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log_request(
        self,
        *,
        request_id: str,
        endpoint: str,
        ticket_id: str | None,
        status_code: int,
        latency_ms: float,
        category: str | None = None,
        category_confidence: str | None = None,
        tools_called: list[str] | None = None,
        cited_chunks: list[str] | None = None,
        escalated: bool | None = None,
        guardrail_triggered: bool | None = None,
        guardrail_reasons: list[str] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "endpoint": endpoint,
            "ticket_id": ticket_id,
            "status_code": status_code,
            "category": category,
            "category_confidence": category_confidence,
            "tools_called": list(tools_called) if tools_called is not None else [],
            "cited_chunks": list(cited_chunks) if cited_chunks is not None else [],
            "escalated": escalated,
            "guardrail_triggered": guardrail_triggered,
            "guardrail_reasons": list(guardrail_reasons) if guardrail_reasons is not None else [],
            "latency_ms": round(latency_ms, 2),
            "error": error,
        }
        if self.path:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, default=str) + "\n")
        return record
