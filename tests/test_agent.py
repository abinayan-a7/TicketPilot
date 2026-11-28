"""Tests for the agent loop, driven by a scripted FakeLLM (see fakes.py).

Each test scripts what the "model" will say, runs the real loop, and checks what the loop did.
Run just these:  pytest tests/test_agent.py -v
"""
import json

import pytest
from fakes import FakeLLM, text_reply, tool_messages, tool_replies, tool_reply

from ticketpilot.agent import run_agent


def test_known_order_answer_is_grounded_in_tool_result():
    llm = FakeLLM([tool_reply("lookup_order_status", {"order_id": "SO-10421"}), text_reply("It has shipped.")])
    result = run_agent("Where is SO-10421?", llm)

    assert result.answer == "It has shipped."
    assert [c.name for c in result.tool_calls] == ["lookup_order_status"]
    # the tool result must be in the conversation BEFORE the model's second turn
    second_call_messages = llm.seen[1]
    assert "Shipped" in tool_messages(second_call_messages)[0]["content"]


def test_tool_message_carries_the_matching_call_id():
    llm = FakeLLM([tool_reply("lookup_order_status", {"order_id": "SO-10421"}, call_id="abc"), text_reply("ok")])
    run_agent("SO-10421?", llm)
    assert tool_messages(llm.seen[1])[0]["tool_call_id"] == "abc"


def test_unknown_order_not_found_is_sent_to_model():
    llm = FakeLLM([tool_reply("lookup_order_status", {"order_id": "SO-99999"}), text_reply("I couldn't find it.")])
    result = run_agent("Status of SO-99999?", llm)
    assert result.tool_calls[0].result["found"] is False
    assert "not found" in tool_messages(llm.seen[1])[0]["content"].lower()


def test_no_tool_needed():
    llm = FakeLLM([text_reply("Hello! I can check order statuses.")])
    result = run_agent("Hi", llm)
    assert result.answer == "Hello! I can check order statuses."
    assert result.tool_calls == [] and result.steps == 1


def test_two_tool_calls_in_one_reply_are_both_executed():
    llm = FakeLLM(
        [
            tool_replies(
                [
                    ("lookup_order_status", {"order_id": "SO-10421"}, "c1"),
                    ("lookup_order_status", {"order_id": "SO-10424"}, "c2"),
                ]
            ),
            text_reply("One shipped, one on QC hold."),
        ]
    )
    result = run_agent("Status of SO-10421 and SO-10424?", llm)
    assert [c.result["status"] for c in result.tool_calls] == ["Shipped", "QC hold"]
    assert [m["tool_call_id"] for m in tool_messages(llm.seen[1])] == ["c1", "c2"]


def test_malformed_json_arguments_become_an_error_not_a_crash():
    llm = FakeLLM([tool_reply("lookup_order_status", "{not json"), text_reply("Sorry, something went wrong.")])
    result = run_agent("SO-10421?", llm)
    assert "error" in result.tool_calls[0].result
    assert result.answer == "Sorry, something went wrong."


def test_missing_argument_is_a_validation_error():
    llm = FakeLLM([tool_reply("lookup_order_status", {}), text_reply("Which order?")])
    result = run_agent("status?", llm)
    assert result.tool_calls[0].result["error"] == "Invalid arguments"


def test_unknown_tool_name_is_reported_back():
    llm = FakeLLM([tool_reply("delete_all_orders", {}), text_reply("I can't do that.")])
    result = run_agent("delete everything", llm)
    assert "Unknown tool" in result.tool_calls[0].result["error"]


def test_step_limit_stops_a_runaway_loop():
    llm = FakeLLM([tool_reply("lookup_order_status", {"order_id": "SO-10421"}) for _ in range(10)])
    result = run_agent("loop forever", llm, max_steps=3)
    assert result.hit_step_limit is True
    assert len(llm.seen) == 3  # the model was called exactly 3 times, then we stopped
    assert result.answer  # the customer still gets a (fallback) answer


def test_tool_results_are_valid_json_strings():
    llm = FakeLLM([tool_reply("lookup_order_status", {"order_id": "SO-10421"}), text_reply("ok")])
    run_agent("SO-10421?", llm)
    json.loads(tool_messages(llm.seen[1])[0]["content"])  # raises if not valid JSON


def test_chains_customer_then_order():
    llm = FakeLLM(
        [
            tool_reply("lookup_customer", {"email": "procurement@blowpack.example"}, call_id="c1"),
            tool_reply("lookup_order_status", {"order_id": "SO-10421"}, call_id="c2"),
            text_reply("Your order SO-10421 has shipped."),
        ]
    )
    result = run_agent("I'm procurement@blowpack.example, where is our order?", llm)
    assert [c.name for c in result.tool_calls] == ["lookup_customer", "lookup_order_status"]
    assert result.steps == 3
    assert result.answer == "Your order SO-10421 has shipped."
