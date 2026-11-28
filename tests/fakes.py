"""Test helpers: a scripted fake LLM, so agent tests need no network, no key, and give the same result every time."""
import copy
import json


class FakeLLM:
    """Returns pre-written replies in order and records what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []  # a copy of `messages` at every call

    def chat(self, messages, tools):
        self.seen.append(copy.deepcopy(messages))
        return self.replies.pop(0)


def tool_reply(name, arguments, call_id="call_1"):
    """An assistant message that asks for one tool call."""
    return tool_replies([(name, arguments, call_id)])


def tool_replies(calls):
    """An assistant message that asks for several tool calls at once: [(name, arguments, call_id), ...]."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)},
            }
            for name, args, call_id in calls
        ],
    }


def text_reply(text):
    """An assistant message with a plain-text answer (no tools)."""
    return {"role": "assistant", "content": text}


def tool_messages(messages):
    return [m for m in messages if m["role"] == "tool"]
