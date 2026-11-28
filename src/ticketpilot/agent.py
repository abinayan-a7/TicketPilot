"""The agent loop: ask the model, run the tools it asks for, repeat until it answers."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import ValidationError

from .tools import REGISTRY, Tool, tool_schemas
from .trace import Tracer

SYSTEM_PROMPT = """\
You are TicketPilot, the customer support assistant for Meridian Polymers, a supplier of \
polymer resins (HDPE, PP, PET, ABS) to manufacturing companies.

Rules:
- Use the tools to look up order information. Only state order details that appear in a tool result.
- Never invent statuses, dates, quantities, lot numbers or tracking references.
- If a tool says an order was not found, say so plainly and ask the customer to check the \
order number (format SO-12345).
- If a question doesn't need a tool, answer briefly or say what you can help with.
- Keep replies short and professional. Customers are procurement and production staff."""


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
    """Run the tool-calling loop for one customer message."""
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

    fallback = (
        "I couldn't complete your request within the allowed number of steps. "
        "Please try again or provide more specific order details."
    )
    tracer.log("final", answer=fallback, hit_step_limit=True)
    return AgentResult(
        answer=fallback,
        messages=messages,
        tool_calls=records,
        steps=max_steps,
        hit_step_limit=True,
    )