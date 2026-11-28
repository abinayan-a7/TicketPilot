"""Tool calling with nothing else in the way. Read it top to bottom, then run it:

    python scripts/01_first_tool_call.py

No framework, no abstractions: one question, one tool call, one answer.
The package in src/ticketpilot/ does the same thing with validation, error handling,
multiple rounds and tests added.
"""
import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"])
MODEL = os.environ["LLM_MODEL"]


# 1) An ordinary Python function. The model never runs it. YOUR code does.
ORDERS = {
    "SO-10421": {"status": "Shipped", "eta": "2026-12-02", "carrier": "Maersk"},
    "SO-10424": {"status": "QC hold", "eta": None, "carrier": None},
}


def lookup_order_status(order_id: str) -> dict:
    return ORDERS.get(order_id.strip().upper(), {"error": "Order not found"})


# 2) A description of that function that the model CAN read: name, purpose, parameters (JSON Schema).
#    The model only ever sees this description. It never sees the Python code above.
tools = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Look up the current status of a customer's resin order by its sales order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Sales order ID, e.g. 'SO-10421'."}
                },
                "required": ["order_id"],
            },
        },
    }
]

messages = [{"role": "user", "content": "Hi, where is our order SO-10421?"}]

# 3) First request: the model gets the question plus the list of tools, and decides what to do.
first = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
print("=== RAW RESPONSE 1: the model asks us to call a tool ===")
print(json.dumps(first.model_dump(exclude_none=True), indent=2))

msg = first.choices[0].message
if not msg.tool_calls:
    raise SystemExit(f"\nThe model answered without using the tool: {msg.content}")

# 4) The model's reply is only a REQUEST ("please call X with these arguments").
#    We put that request into the history, run the real function, and add the result.
messages.append(
    {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [tc.model_dump(exclude_none=True) for tc in msg.tool_calls],
    }
)
for call in msg.tool_calls:
    args = json.loads(call.function.arguments)  # arguments arrive as a JSON *string*
    result = lookup_order_status(**args)
    print(f"\n=== WE RAN: {call.function.name}({args}) -> {result} ===")
    # tool_call_id tells the model which of its requests this result answers
    messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

# 5) Second request: same conversation plus the tool result. Now the model can answer from real data.
second = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
print("\n=== RAW RESPONSE 2: the final answer ===")
print(json.dumps(second.model_dump(exclude_none=True), indent=2))
print("\nANSWER:", second.choices[0].message.content)

# Try next: change the question to "SO-99999" (unknown order), or to "Hi, who are you?" (no tool needed).
