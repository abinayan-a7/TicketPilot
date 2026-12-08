"""The agent loop: ask the model, run the tools it asks for, repeat until it answers."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from .tools import DATA_DIR, REGISTRY, Tool, tool_schemas
from .trace import Tracer

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are TicketPilot, the AI support triage agent for Meridian Polymers, a B2B supplier of \
polymer resins (virgin HDPE, PP, PET, ABS) to manufacturing companies.

Your job is to triage incoming support tickets and customer messages by calling the right tools \
to gather context, then drafting a concise, accurate reply.

Workflow rules:
1. When handling a support ticket, call `classify_ticket_category` with the ticket subject and body.
2. Always gather facts before replying:
   - If an order ID is given, call `lookup_order_status`.
   - If a customer email is provided and no order ID is given (for example, account order checks \
or commercial/credit-term/rebate inquiries), call `lookup_customer` first so you know their \
company, account tier, and assigned account manager. Then call `lookup_order_status` for their \
orders if they asked about order status.
   - If an order ID is not found and a customer email was provided, also call `lookup_customer` \
to check whether their account exists under that email.
   - If the customer mentions a refund, credit note, damage claim, or quality claim, ALWAYS call \
both `lookup_order_status` and `check_claim_eligibility` before replying.
   - If the customer asks for a Certificate of Analysis (CoA) or lab test results (such as MFI, IV, \
moisture, density, or Izod), call `lookup_lot_coa` with the lot number (call `lookup_order_status` \
first if you need to look up the lot number).
3. Escalation:
   - Call `escalate_to_human` whenever a customer asks for legal or regulatory compliance \
declarations/indemnification, commercial pricing/rebate/credit-term changes, or anything you \
cannot reliably resolve with the available tools.
   - Still check any relevant customer, order, or CoA context first, and name the assigned team \
(and account manager if known) clearly in your reply.

Strict accuracy boundaries:
- Only state order details, claim eligibility, and CoA test values that appear in a tool result.
- Never invent statuses, dates, quantities, lot numbers, tracking references, or lab test readings.
- If a CoA status is 'Pending QC release', tell the customer plainly that the lot is undergoing QC \
re-testing and CoA values are not yet released.
- If an order, customer, or lot is not found, say so plainly and ask them to verify the ID.
- Keep replies concise, plain-text email style (no LaTeX math like `$\\le$`), and professional. \
Customers are B2B procurement, logistics, and plant QA staff."""


class ChatLLM(Protocol):
    """Anything with this `chat` method can drive the agent: the real provider or a test fake.

    Returns one assistant message dict in OpenAI format (see llm.py for the exact shape).
    """

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]: ...


@dataclass
class ToolCallRecord:
    name: str
    arguments: Any
    result: dict[str, Any]


@dataclass
class AgentResult:
    answer: str
    messages: list[dict[str, Any]]
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    steps: int = 0
    hit_step_limit: bool = False


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    subject: str
    body: str
    customer_email: str | None = None
    order_id: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Ticket:
        return cls(
            ticket_id=data["ticket_id"],
            subject=data["subject"],
            body=data["body"],
            customer_email=data.get("customer_email"),
            order_id=data.get("order_id"),
        )


@dataclass
class TriageResult:
    ticket_id: str
    subject: str
    category: str
    category_confidence: str
    tools_called: list[str]
    escalated: bool
    escalation_team: str | None
    escalation_reason: str | None
    draft_reply: str
    steps: int
    hit_step_limit: bool
    agent_result: AgentResult

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "subject": self.subject,
            "category": self.category,
            "category_confidence": self.category_confidence,
            "tools_called": self.tools_called,
            "tool_call_details": [
                {"name": c.name, "arguments": c.arguments, "result": c.result}
                for c in self.agent_result.tool_calls
            ],
            "escalated": self.escalated,
            "escalation_team": self.escalation_team,
            "escalation_reason": self.escalation_reason,
            "steps": self.steps,
            "hit_step_limit": self.hit_step_limit,
            "draft_reply": self.draft_reply,
        }


def load_tickets(path: str | Path | None = None) -> list[Ticket]:
    """Load support tickets from a JSON file (defaults to data/tickets.json)."""
    target = Path(path) if path else DATA_DIR / "tickets.json"
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [Ticket.from_dict(item) for item in raw]


def format_ticket_prompt(ticket: Ticket) -> str:
    """Format a structured Ticket object into the user message sent to the triage agent."""
    lines = [
        f"Support Ticket: {ticket.ticket_id}",
        f"From: {ticket.customer_email or 'Not provided'}",
        f"Order ID: {ticket.order_id or 'Not provided'}",
        f"Subject: {ticket.subject}",
        "",
        ticket.body,
    ]
    return "\n".join(lines)


def execute_tool_call(name: str, raw_arguments: str, registry: dict[str, Tool]) -> tuple[Any, dict[str, Any]]:
    """Run one model-requested tool call safely. Always returns (parsed_args, result); never raises.

    The model can ask for a tool that doesn't exist, send broken JSON or leave out arguments.
    Each of those problems is returned *as the tool result*, so the model sees what went wrong
    and can recover (ask the customer, retry), instead of the whole program crashing.
    """
    tool = registry.get(name)
    if tool is None:
        return {}, {"error": f"Unknown tool '{name}'", "available_tools": sorted(registry)}

    try:
        args = json.loads(raw_arguments) if raw_arguments else {}
    except json.JSONDecodeError:
        return {}, {"error": "Tool arguments were not valid JSON"}
    if not isinstance(args, dict):
        return args, {"error": "Tool arguments must be a JSON object"}

    try:
        validated = tool.args_model(**args)
    except ValidationError as e:
        problems = [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
        return args, {"error": "Invalid arguments", "details": problems}

    try:
        return args, tool.func(**validated.model_dump())
    except Exception as e:  # a buggy tool must not crash the agent
        return args, {"error": f"Tool failed with {type(e).__name__}"}


def run_agent(
    user_message: str,
    llm: ChatLLM,
    registry: dict[str, Tool] | None = None,
    max_steps: int = 5,
    tracer: Tracer | None = None,
) -> AgentResult:
    """Run the multi-round tool-calling loop for one customer message."""
    registry = REGISTRY if registry is None else registry
    tracer = tracer or Tracer()
    schemas = tool_schemas(registry)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    records: list[ToolCallRecord] = []
    tracer.log("user", content=user_message)

    for step in range(1, max_steps + 1):
        reply = llm.chat(messages, schemas)
        messages.append(reply)

        tool_calls = reply.get("tool_calls") or []
        if not tool_calls:
            answer = reply.get("content") or ""
            tracer.log("final", answer=answer)
            return AgentResult(
                answer=answer,
                messages=messages,
                tool_calls=records,
                steps=step,
            )

        for call in tool_calls:
            fn = call.get("function", {})
            name = fn.get("name", "")
            raw_arguments = fn.get("arguments", "")

            tracer.log("tool_call", name=name, raw_arguments=raw_arguments)
            args, result = execute_tool_call(name, raw_arguments, registry)
            tracer.log("tool_result", name=name, result=result)

            records.append(ToolCallRecord(name=name, arguments=args, result=result))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result),
                }
            )

    warning_msg = f"Safety cap reached: agent stopped after {max_steps} rounds ({len(records)} tool calls)."
    logger.warning(warning_msg)
    tracer.log("warning", message=warning_msg, max_steps=max_steps, tool_call_count=len(records))

    fallback = (
        "I couldn't complete your request within the allowed number of steps. "
        "Please try again or provide more specific order details, or a human support specialist will follow up."
    )
    tracer.log("final", answer=fallback, hit_step_limit=True)
    return AgentResult(
        answer=fallback,
        messages=messages,
        tool_calls=records,
        steps=max_steps,
        hit_step_limit=True,
    )


def triage_ticket(
    ticket: Ticket,
    llm: ChatLLM,
    registry: dict[str, Tool] | None = None,
    max_steps: int = 5,
    tracer: Tracer | None = None,
) -> TriageResult:
    """Run the triage agent on a structured support Ticket and extract triage metadata."""
    prompt = format_ticket_prompt(ticket)
    agent_result = run_agent(prompt, llm, registry=registry, max_steps=max_steps, tracer=tracer)

    category = "unclassified"
    category_confidence = "none"
    escalated = False
    escalation_team: str | None = None
    escalation_reason: str | None = None

    for record in agent_result.tool_calls:
        if record.name == "classify_ticket_category" and "category" in record.result:
            category = record.result["category"]
            category_confidence = record.result.get("confidence", "unknown")
        elif record.name == "escalate_to_human" and record.result.get("escalated") is True:
            escalated = True
            escalation_team = record.result.get("assigned_team")
            escalation_reason = record.result.get("reason")

    return TriageResult(
        ticket_id=ticket.ticket_id,
        subject=ticket.subject,
        category=category,
        category_confidence=category_confidence,
        tools_called=[c.name for c in agent_result.tool_calls],
        escalated=escalated,
        escalation_team=escalation_team,
        escalation_reason=escalation_reason,
        draft_reply=agent_result.answer,
        steps=agent_result.steps,
        hit_step_limit=agent_result.hit_step_limit,
        agent_result=agent_result,
    )
