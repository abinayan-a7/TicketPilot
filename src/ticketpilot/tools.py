"""Tools: the Python functions the model is allowed to ask for.

Each tool is a plain function plus a Pydantic model describing its arguments.
The JSON schema sent to the LLM is generated from that Pydantic model, so the schema
the model sees and the validation we run cannot get out of sync.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

from pydantic import BaseModel, Field

from .rag import PolicyIndex

DATA_DIR = Path(__file__).parent / "data"

# Deterministic reference date aligned with the synthetic late-2026 dataset
# so claim-window calculations and tests never drift over time.
REFERENCE_DATE = date(2026, 12, 3)
CLAIM_WINDOW_DAYS = 30


def load_records(filename: str, key: str) -> dict[str, dict[str, Any]]:
    """Load a JSON list of records from data/ and index it by `key`, e.g. order_id -> order."""
    records = json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
    return {r[key]: r for r in records}


ORDERS = load_records("orders.json", key="order_id")
CUSTOMERS = load_records("customers.json", key="email")
COAS = load_records("coa.json", key="lot_no")


CUSTOMER_VISIBLE_FIELDS: tuple[str, ...] = (
    "grade",
    "product",
    "quantity_mt",
    "packaging",
    "incoterm",
    "ship_date",
    "delivery_date",
    "carrier",
    "tracking_ref",
    "lot_no",
    "status_note",
    "status",
    "eta",
)

COA_VISIBLE_FIELDS: tuple[str, ...] = (
    "grade",
    "product",
    "production_date",
    "coa_status",
    "qc_approved_by",
    "properties",
    "status_note",
)


# =============================================================================
# Normalisation helpers
# =============================================================================
def normalise_order_id(raw: str) -> str:
    cleaned = raw.strip().upper()
    match = re.fullmatch(r"SO[-\s]?(\d+)", cleaned)
    if match:
        return f"SO-{match.group(1)}"
    return cleaned


def normalise_lot_no(raw: str) -> str:
    cleaned = raw.strip().upper()
    match = re.fullmatch(r"L(\d{4})[-\s]?(\d{4})", cleaned)
    if match:
        return f"L{match.group(1)}-{match.group(2)}"
    return cleaned


# =============================================================================
# Tool 1: lookup_order_status
# =============================================================================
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


# =============================================================================
# Tool 2: lookup_customer
# =============================================================================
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
# Tool 3: classify_ticket_category
# =============================================================================
CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "quality": (
        "coa",
        "certificate of analysis",
        "mfi",
        "melt flow",
        "intrinsic viscosity",
        "iv",
        "density",
        "izod",
        "escr",
        "hdt",
        "moisture",
        "off-spec",
        "yellowing",
        "contamination",
        "qc",
        "quality",
        "lot coa",
        "acetaldehyde",
        "compliance",
        "food-contact",
        "torn",
        "damage",
        "damaged",
    ),
    "billing": (
        "refund",
        "credit note",
        "credit claim",
        "credit terms",
        "claim",
        "invoice",
        "billing",
        "payment",
        "rebate",
        "discount",
        "price",
        "pricing",
        "penalty",
        "indemnification",
    ),
    "shipping": (
        "ship",
        "shipped",
        "shipping",
        "shipment",
        "vessel",
        "eta",
        "tracking",
        "dispatch",
        "schedule",
        "delivery",
        "delivered",
        "carrier",
        "container",
        "port",
        "truck",
        "incoterm",
        "freight",
        "transit",
        "warehouse",
        "status",
    ),
}

# Tie-break order when two categories match the same number of keywords.
_CATEGORY_PRIORITY: tuple[str, ...] = ("quality", "billing", "shipping")

# Fallback patterns used ONLY when no primary category keyword matched, so they
# never skew tie-breaks on multi-keyword billing/quality tickets.
_ORDER_REF_FALLBACK_RE = re.compile(r"\b(?:so[-\s]?\d{4,}|orders?)\b", re.IGNORECASE)
_PREDRYING_FALLBACK_RE = re.compile(r"\b(?:pre-?dry(?:ing)?|drying)\b", re.IGNORECASE)


def classify_ticket_category(text: str) -> dict[str, Any]:
    """Classify a support ticket into shipping, quality, billing, or other via keyword rules."""
    lowered = text.lower()
    matches_by_cat: dict[str, list[str]] = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        hits: list[str] = []
        for kw in keywords:
            pattern = r"\b" + re.escape(kw) + r"\b"
            if re.search(pattern, lowered):
                hits.append(kw)
        matches_by_cat[category] = hits

    best_cat = "other"
    best_count = 0
    for category in _CATEGORY_PRIORITY:
        count = len(matches_by_cat[category])
        if count > best_count:
            best_cat = category
            best_count = count

    if best_count == 0:
        if _PREDRYING_FALLBACK_RE.search(lowered):
            best_cat = "quality"
            confidence = "medium"
            matched = ["pre-drying"]
        elif _ORDER_REF_FALLBACK_RE.search(lowered):
            best_cat = "shipping"
            confidence = "medium"
            matched = ["order_ref"]
        else:
            confidence = "low"
            matched = []
    elif best_count >= 2:
        counts = sorted((len(v) for v in matches_by_cat.values()), reverse=True)
        confidence = "high" if counts[0] > counts[1] else "medium"
        matched = matches_by_cat.get(best_cat, [])
    else:
        confidence = "medium"
        matched = matches_by_cat.get(best_cat, [])

    return {
        "category": best_cat,
        "confidence": confidence,
        "matched_keywords": matched,
        "scores": {cat: len(hits) for cat, hits in matches_by_cat.items()},
    }


class ClassifyTicketCategoryArgs(BaseModel):
    text: str = Field(
        min_length=1,
        description="The ticket subject and body text to classify into shipping, quality, billing, or other.",
    )


# =============================================================================
# Tool 4: check_claim_eligibility
# =============================================================================
def check_claim_eligibility(order_id: str, as_of_date: date | None = None) -> dict[str, Any]:
    """Check whether a sales order is eligible for a B2B quality/credit claim or refund."""
    norm_id = normalise_order_id(order_id)
    record = ORDERS.get(norm_id)
    if record is None:
        return {
            "found": False,
            "order_id": norm_id,
            "eligible": False,
            "claim_window_days": CLAIM_WINDOW_DAYS,
            "reason": "Order not found.",
        }

    status = record["status"]
    ref_date = as_of_date or REFERENCE_DATE

    if status == "Delivered":
        raw_delivered = record.get("delivery_date") or record.get("eta")
        delivered = date.fromisoformat(raw_delivered)
        days_since = (ref_date - delivered).days
        eligible = 0 <= days_since <= CLAIM_WINDOW_DAYS
        if eligible:
            days_left = CLAIM_WINDOW_DAYS - days_since
            reason = (
                f"Eligible: delivered on {delivered.isoformat()} ({days_since} days ago, "
                f"{days_left} days remaining in the {CLAIM_WINDOW_DAYS}-day post-delivery claim window). "
                "Requires lot number, damage/defect photos, and retained resin sample for QC review."
            )
        else:
            reason = (
                f"Not eligible: delivered on {delivered.isoformat()} ({days_since} days ago), "
                f"which exceeds the {CLAIM_WINDOW_DAYS}-day post-delivery claim window."
            )
        return {
            "found": True,
            "order_id": norm_id,
            "status": status,
            "lot_no": record.get("lot_no"),
            "delivery_date": delivered.isoformat(),
            "days_since_delivery": days_since,
            "claim_window_days": CLAIM_WINDOW_DAYS,
            "eligible": eligible,
            "reason": reason,
        }

    status_reasons = {
        "Shipped": (
            "Not eligible yet: order is currently in transit and has not been delivered. "
            "Claims can only be opened after delivery and incoming inspection."
        ),
        "In production": (
            "Not eligible: order is still in production and has not shipped. "
            "Contact your account manager for order changes or cancellation."
        ),
        "Ready for dispatch": (
            "Not eligible: order is packed and awaiting pickup, not yet delivered. "
            "Contact your account manager for pre-dispatch changes."
        ),
        "QC hold": (
            "Not eligible: order is currently on QC hold and has not shipped. "
            "No post-delivery claim applies while the lot awaits QC release."
        ),
        "Cancelled": (
            "Not eligible: order was already cancelled and cannot be submitted for a delivery or quality claim. "
            "Contact billing or your account manager regarding any prepayment or credit balance."
        ),
    }
    return {
        "found": True,
        "order_id": norm_id,
        "status": status,
        "lot_no": record.get("lot_no"),
        "claim_window_days": CLAIM_WINDOW_DAYS,
        "eligible": False,
        "reason": status_reasons.get(status, f"Not eligible: order status is '{status}'."),
    }


class CheckClaimEligibilityArgs(BaseModel):
    order_id: str = Field(
        min_length=1,
        description="The sales order ID to check for quality/credit claim or refund eligibility, e.g. 'SO-10423'.",
    )


# =============================================================================
# Tool 5: lookup_lot_coa
# =============================================================================
def lookup_lot_coa(lot_no: str) -> dict[str, Any]:
    """Return customer-visible Certificate of Analysis data for a resin lot, filtering internal QC notes."""
    norm_lot = normalise_lot_no(lot_no)
    record = COAS.get(norm_lot)
    if record is None:
        return {
            "found": False,
            "lot_no": norm_lot,
            "error": "Lot CoA not found",
        }

    result: dict[str, Any] = {
        "found": True,
        "lot_no": norm_lot,
    }
    for field in COA_VISIBLE_FIELDS:
        if field in record:
            result[field] = record[field]
    return result


class LookupLotCoaArgs(BaseModel):
    lot_no: str = Field(
        min_length=1,
        description="The resin production lot number, e.g. 'L2611-0457' or 'L2610-0391'.",
    )


# =============================================================================
# Tool 6: escalate_to_human
# =============================================================================
def _route_escalation_team(reason: str) -> str:
    lowered = reason.lower()
    if any(k in lowered for k in ("legal", "indemnif", "penalty", "compliance", "fda", "eu 10/2011", "regulatory")):
        return "Legal & Regulatory Compliance"
    if any(k in lowered for k in ("credit terms", "rebate", "discount", "pricing", "contract", "commercial")):
        return "Account Management"
    if any(k in lowered for k in ("qc", "off-spec", "contamination", "yellowing", "lab", "technical")):
        return "Technical Services & QC"
    return "Senior Support Desk"


def escalate_to_human(
    reason: str,
    priority: Literal["normal", "high", "urgent"] = "normal",
    order_id: str | None = None,
) -> dict[str, Any]:
    """Hand off a ticket to a human team when it involves legal/regulatory commitments, commercial terms, or uncertainty."""
    cleaned_reason = reason.strip()
    team = _route_escalation_team(cleaned_reason)
    norm_order = normalise_order_id(order_id) if order_id else None
    return {
        "escalated": True,
        "priority": priority,
        "assigned_team": team,
        "reason": cleaned_reason,
        "order_id": norm_order,
        "next_step": f"Escalated to {team} ({priority} priority) for human review.",
    }


class EscalateToHumanArgs(BaseModel):
    reason: str = Field(
        min_length=5,
        description="Clear explanation of why a human specialist needs to handle this ticket.",
    )
    priority: Literal["normal", "high", "urgent"] = Field(
        default="normal",
        description="Urgency level: 'urgent' for legal/penalty deadlines or line-stoppage risk, 'high' for active quality claims, 'normal' otherwise.",
    )
    order_id: str | None = Field(
        default=None,
        description="Related sales order ID if one is mentioned, e.g. 'SO-10423'.",
    )


# =============================================================================
# Tool 7: search_policy_docs (Week 3 RAG)
# =============================================================================
_POLICY_INDEX: PolicyIndex | None = None
_REQUEST_POLICY_INDEX: contextvars.ContextVar[PolicyIndex | None] = contextvars.ContextVar(
    "ticketpilot_request_policy_index",
    default=None,
)


def set_policy_index(index: PolicyIndex | None) -> None:
    """Override the module-level PolicyIndex (used by tests or custom cache/embedder setups)."""
    global _POLICY_INDEX
    _POLICY_INDEX = index


@contextlib.contextmanager
def policy_index_override(index: PolicyIndex) -> Iterator[None]:
    """Temporarily bind a request-scoped PolicyIndex (e.g., for per-request BYOK embeddings)."""
    token = _REQUEST_POLICY_INDEX.set(index)
    try:
        yield
    finally:
        _REQUEST_POLICY_INDEX.reset(token)


def get_policy_index() -> PolicyIndex:
    """Return the active PolicyIndex (request-scoped override first, else module singleton)."""
    scoped = _REQUEST_POLICY_INDEX.get()
    if scoped is not None:
        return scoped
    global _POLICY_INDEX
    if _POLICY_INDEX is None:
        from .llm import OpenAICompatEmbedder

        _POLICY_INDEX = PolicyIndex(embedder=OpenAICompatEmbedder())
    return _POLICY_INDEX


def search_policy_docs(query: str, top_k: int = 3) -> dict[str, Any]:
    """Retrieve the top-k most relevant policy or technical datasheet chunks by cosine similarity."""
    return get_policy_index().search(query=query, top_k=top_k)


class SearchPolicyDocsArgs(BaseModel):
    query: str = Field(
        min_length=2,
        description=(
            "Natural-language search query describing the policy rule, deadline, Incoterm, "
            "CoA/QC rule, escalation rule, or resin grade specification to look up."
        ),
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Number of most relevant policy chunks to return (default 3, max 5).",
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
            "Look up the current status, lot number, shipping details, delivery date, and ETA of a customer's "
            "resin order by its sales order ID (format SO-12345)."
        ),
        args_model=LookupOrderStatusArgs,
        func=lookup_order_status,
    ),
    "lookup_customer": Tool(
        name="lookup_customer",
        description=(
            "Look up a B2B customer account by email address to find their company details, "
            "account tier, assigned account manager, and list of sales order IDs. Call this when "
            "a customer email is provided without an order ID (including commercial/credit-term "
            "requests or multi-order status checks), or when a given order ID is not found."
        ),
        args_model=LookupCustomerArgs,
        func=lookup_customer,
    ),
    "classify_ticket_category": Tool(
        name="classify_ticket_category",
        description=(
            "Classify a customer support ticket into one of four categories (shipping, quality, billing, other) "
            "using its subject and body text. Call this once per support ticket during triage."
        ),
        args_model=ClassifyTicketCategoryArgs,
        func=classify_ticket_category,
    ),
    "check_claim_eligibility": Tool(
        name="check_claim_eligibility",
        description=(
            "Check whether a sales order is eligible for a quality/credit claim or refund based on its "
            "delivery status and Meridian Polymers' 30-day post-delivery claim window."
        ),
        args_model=CheckClaimEligibilityArgs,
        func=check_claim_eligibility,
    ),
    "lookup_lot_coa": Tool(
        name="lookup_lot_coa",
        description=(
            "Look up the Certificate of Analysis (CoA) test values (such as MFI, IV, moisture, density, Izod) "
            "and QC release status for a resin lot number (format L2611-0457). Use after getting the lot_no "
            "from lookup_order_status if the customer asks about CoA or lab properties."
        ),
        args_model=LookupLotCoaArgs,
        func=lookup_lot_coa,
    ),
    "escalate_to_human": Tool(
        name="escalate_to_human",
        description=(
            "Escalate a ticket to a human specialist team. Use whenever a customer requests legal/regulatory "
            "declarations or indemnification, commercial contract pricing/volume-rebate/credit-term approvals, "
            "or when you cannot resolve the issue reliably with the available tools. First call "
            "search_policy_docs to check escalation boundaries; do NOT escalate routine inquiries already "
            "answered by policy (such as port-delay freight-rebate exclusions or expired claim windows)."
        ),
        args_model=EscalateToHumanArgs,
        func=escalate_to_human,
    ),
    "search_policy_docs": Tool(
        name="search_policy_docs",
        description=(
            "Search Meridian Polymers' internal policy documents and technical datasheets (refund/claim rules, "
            "30-day deadline, required evidence, shipping/Incoterms/transit-delay rules, QC hold/CoA disclosure rules, "
            "pre-drying and storage guidelines, escalation boundaries, and supported resin grades). Call this before "
            "drafting any reply that mentions a policy rule, deadline, refund, processing guideline, or product portfolio question."
        ),
        args_model=SearchPolicyDocsArgs,
        func=search_policy_docs,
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
