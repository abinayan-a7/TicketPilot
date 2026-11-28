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
    """Run the tool-calling loop for one customer message.

    The loop (sketch it on paper before you write code):

        messages = [system prompt, user message]
        repeat at most `max_steps` times:
            reply = llm.chat(messages, schemas)
            append reply to messages
            if reply has no tool_calls:
                -> the model has answered. Return it.
            for each tool call in the reply:
                run it with execute_tool_call(...)
                append a {"role": "tool", ...} message with the result
        if the loop runs out, the model never stopped asking for tools -> give up safely
    """
    registry = REGISTRY if registry is None else registry
    tracer = tracer or Tracer()
    schemas = tool_schemas(registry)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    records: list[ToolCallRecord] = []
    tracer.log("user", content=user_message)

    # TODO(you): write the loop described in the docstring. Hints:
    #   - `for step in range(1, max_steps + 1):`
    #   - a reply looks like {"role": "assistant", "content": "...", "tool_calls": [...]};
    #     "tool_calls" may be missing entirely -> use reply.get("tool_calls") or []
    #   - each call looks like {"id": "...", "function": {"name": "...", "arguments": "<JSON string>"}}
    #   - execute_tool_call(name, raw_arguments, registry) returns (args, result) and never raises
    #   - the tool message must carry the id of the call it answers:
    #         {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}
    #   - append ToolCallRecord(name, args, result) to `records` for every call (tests and evals read these)
    #   - log as you go so you can watch the flow in the terminal:
    #         tracer.log("tool_call", name=..., raw_arguments=...)
    #         tracer.log("tool_result", name=..., result=...)
    #         tracer.log("final", answer=...)
    #   - success:  return AgentResult(answer=..., messages=messages, tool_calls=records, steps=step)
    #   - after the loop: log "final" with hit_step_limit=True and return an AgentResult with a
    #     polite fallback answer, steps=max_steps, hit_step_limit=True
    raise NotImplementedError("TODO(you): implement the agent loop")
