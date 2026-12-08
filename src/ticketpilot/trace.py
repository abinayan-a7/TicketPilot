"""Tiny trace logger: one JSON object per line in a file, plus readable console output."""
from __future__ import annotations

import json
import time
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
