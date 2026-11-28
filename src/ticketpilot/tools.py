"""Tools: the Python functions the model is allowed to ask for.

Each tool is a plain function plus a Pydantic model describing its arguments.
The JSON schema sent to the LLM is generated from that Pydantic model, so the schema
the model sees and the validation we run cannot get out of sync.
"""
from __future__ import annotations

import json
import re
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
CUSTOMERS = load_records("customers.json", key="email")


CUSTOMER_VISIBLE_FIELDS: tuple[str, ...] = (
    "grade",
    "product",
    "quantity_mt",
    "packaging",
    "incoterm",
    "ship_date",
    "carrier",
    "tracking_ref",
    "lot_no",
    "status_note",
    "status",
    "eta",
)


def normalise_order_id(raw: str) -> str:
    cleaned = raw.strip().upper()
    match = re.fullmatch(r"SO[-\s]?(\d+)", cleaned)
    if match:
        return f"SO-{match.group(1)}"
    return cleaned


def lookup_order_status(order_id: str) -> dict[str, Any]:
    norm_id = normalise_order_id(order_id)
    record = ORDERS.get(norm_id)
    if record is None:
        return {
            "found": False,
            "order_id": norm_id,
            "error": "Order not found",
        }

    result: dict[str, Any] = {
        "found": True,
        "order_id": norm_id,
    }

    for field in CUSTOMER_VISIBLE_FIELDS:
        if field in record:
            result[field] = record[field]
    return result


class LookupOrderStatusArgs(BaseModel):
    order_id: str = Field(
        min_length=1,
        description="The sales order ID as the customer wrote it, e.g. 'SO-10421'.",
    )


def lookup_customer(email: str) -> dict[str, Any]:
    key = email.strip().lower()
    customer = CUSTOMERS.get(key)
    if customer is None:
        return {
            "found": False,
            "email": key,
            "error": "Customer not found",
        }
    return {
        "found": True,
        **customer,
    }


class LookupCustomerArgs(BaseModel):
    email: str = Field(
        min_length=3,
        description="Customer email address, e.g. 'procurement@blowpack.example'.",
    )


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
    "lookup_customer": Tool(
        name="lookup_customer",
        description=(
            "Look up a B2B customer account by email address to find their company details, "
            "account manager, and list of sales order IDs."
        ),
        args_model=LookupCustomerArgs,
        func=lookup_customer,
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