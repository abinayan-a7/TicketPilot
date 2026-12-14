"""Test helpers: a scripted fake LLM and deterministic fake embedder, so tests need no network or key."""
import copy
import hashlib
import json
import math
import re


class FakeEmbedder:
    """Deterministic feature-hashing embedder for offline RAG tests.

    Records every call and text embedded so tests can prove embedding cache hits.
    """

    def __init__(self, model: str = "fake-embed-v1", dim: int = 256):
        self.model = model
        self.dim = dim
        self.embed_calls = 0
        self.embedded_texts: list[str] = []

    def _vectorize(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls += 1
        self.embedded_texts.extend(texts)
        return [self._vectorize(t) for t in texts]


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
