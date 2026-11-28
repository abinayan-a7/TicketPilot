"""Tools: the Python functions the model is allowed to ask for.

Each tool is a plain function plus a Pydantic model describing its arguments.
The JSON schema sent to the LLM is generated from that Pydantic model, so the schema
the model sees and the validation we run cannot get out of sync.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

DATA_DIR = Path(__file__).parent / "data"


def load_records(filename: str, key: str) -> dict[str, dict[str, Any]]:
    """Load a JSON list of records from data/ and index it by `key`, e.g. order_id -> order."""
    records = json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
    return {r[key]: r for r in records}


ORDERS = load_records("orders.json", key="order_id")


# =============================================================================
# Tool 1: lookup_order_status
# =============================================================================

# TODO(you) 1/3: decide which order fields a CUSTOMER may see.
#   Open data/orders.json and go through every field. Anything internal (credit terms,
#   margin notes, production problems) must NEVER be returned. Whatever a tool returns
#   goes to the model, and the model may repeat it to the customer.
CUSTOMER_VISIBLE_FIELDS: tuple[str, ...] = ()


def normalise_order_id(raw: str) -> str:
    """Turn what a customer typed into our canonical ID format.

    TODO(you) 2/3. Required behaviour (tests/test_tools.py checks it):
        "SO-10421", "so-10421", "  SO-10421 ", "SO10421", "so 10421"  ->  "SO-10421"
        anything that is not SO + digits: just trimmed and upper-cased, e.g. " a123 " -> "A123"
    Hints: str.strip(), str.upper(), str.replace(); or the `re` module if you want to try it.
    """
    raise NotImplementedError("TODO(you): implement normalise_order_id")


def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Return the customer-visible status of an order, or a clear not-found result.

    TODO(you) 3/3. Contract (tests/test_tools.py checks it):
        found:     {"found": True,  "order_id": "SO-10421", <only CUSTOMER_VISIBLE_FIELDS>...}
        not found: {"found": False, "order_id": "SO-99999", "error": "Order not found"}
    Steps: normalise the ID -> look it up in ORDERS -> build the result dict.
    Why return an error dict instead of raising an exception? Think about it, you'll
    explain it in the README.
    """
    raise NotImplementedError("TODO(you): implement lookup_order_status")


class LookupOrderStatusArgs(BaseModel):
    order_id: str = Field(
        min_length=1,
        description="The sales order ID as the customer wrote it, e.g. 'SO-10421'.",
    )


# =============================================================================
# Tool 2 (stretch goal): lookup_customer(email)
# =============================================================================
# Once tools 1 and the agent loop work:
#   1. CUSTOMERS = load_records("customers.json", key="email")
#   2. write lookup_customer(email) following the same found / not-found contract
#   3. write a LookupCustomerArgs model
#   4. register it in REGISTRY below
#   5. un-skip test_chains_customer_then_order in tests/test_agent.py


# =============================================================================
# Registry: maps tool name -> everything needed to describe and run it
# =============================================================================
@dataclass(frozen=True)
class Tool:
    name: str
    description: str  # the model reads this to decide WHEN to call the tool, so be specific
    args_model: type[BaseModel]
    func: Callable[..., dict[str, Any]]


REGISTRY: dict[str, Tool] = {
    "lookup_order_status": Tool(
        name="lookup_order_status",
        description=(
            "Look up the current status, lot number, shipping details and ETA of a customer's "
            "resin order by its sales order ID (format SO-12345)."
        ),
        args_model=LookupOrderStatusArgs,
        func=lookup_order_status,
    ),
}


def _strip_titles(node: Any) -> Any:
    """Pydantic adds 'title' keys to schemas; they only add noise for the model."""
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if k != "title"}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


def tool_schemas(registry: dict[str, Tool] | None = None) -> list[dict[str, Any]]:
    """Build the `tools` list in OpenAI function-calling format (what the model sees)."""
    registry = REGISTRY if registry is None else registry
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": _strip_titles(t.args_model.model_json_schema()),
            },
        }
        for t in registry.values()
    ]
