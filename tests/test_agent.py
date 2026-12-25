"""Tests for the agent loop and triage wrapper, driven by a scripted FakeLLM (see fakes.py).

Each test scripts what the "model" will say, runs the real loop, and checks what the loop did.
Run just these:  pytest tests/test_agent.py -v
"""
import json
import logging

from fakes import FakeEmbedder, FakeLLM, text_reply, tool_messages, tool_replies, tool_reply

from ticketpilot.agent import Ticket, extract_citations, load_tickets, run_agent, triage_ticket
from ticketpilot.rag import PolicyIndex
from ticketpilot.tools import set_policy_index
from ticketpilot.trace import Tracer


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


def test_step_limit_stops_a_runaway_loop_and_logs_warning(caplog, tmp_path):
    trace_file = tmp_path / "cap.jsonl"
    llm = FakeLLM([tool_reply("lookup_order_status", {"order_id": "SO-10421"}) for _ in range(10)])

    with caplog.at_level(logging.WARNING, logger="ticketpilot.agent"):
        result = run_agent("loop forever", llm, max_steps=3, tracer=Tracer(trace_file))

    assert result.hit_step_limit is True
    assert len(llm.seen) == 3  # the model was called exactly 3 times, then we stopped
    assert result.answer  # the customer still gets a (fallback) answer
    assert any("Safety cap reached" in rec.message for rec in caplog.records)

    events = [json.loads(line)["event"] for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert "warning" in events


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


# --- Week 2: multi-tool triage & escalation -----------------------------------
def test_triage_ticket_multi_tool_claim_and_coa_flow():
    ticket = Ticket(
        ticket_id="T-003",
        customer_email="supply@ceylonbottling.example",
        order_id="SO-10423",
        subject="Moisture/damage claim eligibility for delivered PET shipment SO-10423",
        body="Two jumbo bags arrived with torn liners. Can we file a claim and see CoA moisture?",
    )
    llm = FakeLLM(
        [
            tool_replies(
                [
                    ("classify_ticket_category", {"text": f"{ticket.subject} {ticket.body}"}, "c1"),
                    ("lookup_order_status", {"order_id": "SO-10423"}, "c2"),
                    ("check_claim_eligibility", {"order_id": "SO-10423"}, "c3"),
                ]
            ),
            tool_reply("lookup_lot_coa", {"lot_no": "L2610-0391"}, call_id="c4"),
            text_reply("Order SO-10423 is eligible for a claim. Lot L2610-0391 CoA moisture was 0.18%."),
        ]
    )

    res = triage_ticket(ticket, llm)
    assert res.ticket_id == "T-003"
    assert res.category == "quality"
    assert res.tools_called == [
        "classify_ticket_category",
        "lookup_order_status",
        "check_claim_eligibility",
        "lookup_lot_coa",
    ]
    assert res.escalated is False
    assert res.steps == 3
    assert "0.18%" in res.draft_reply


def test_triage_ticket_records_human_escalation():
    ticket = Ticket(
        ticket_id="T-011",
        customer_email="supply@ceylonbottling.example",
        order_id="SO-10423",
        subject="EU 10/2011 food-contact compliance declaration & legal indemnification",
        body="Need signed legal indemnification letter by Friday.",
    )
    llm = FakeLLM(
        [
            tool_replies(
                [
                    ("classify_ticket_category", {"text": f"{ticket.subject} {ticket.body}"}, "c1"),
                    (
                        "escalate_to_human",
                        {
                            "reason": "Customer requested EU 10/2011 compliance declaration and legal indemnification",
                            "priority": "urgent",
                            "order_id": "SO-10423",
                        },
                        "c2",
                    ),
                ]
            ),
            text_reply("I have escalated this to our Legal & Regulatory Compliance team with urgent priority."),
        ]
    )

    res = triage_ticket(ticket, llm)
    assert res.escalated is True
    assert res.escalation_team == "Legal & Regulatory Compliance"
    assert "indemnification" in (res.escalation_reason or "").lower()
    assert res.hit_step_limit is False


def test_load_sample_tickets_dataset():
    tickets = load_tickets()
    assert 10 <= len(tickets) <= 15
    assert all(t.ticket_id and t.subject and t.body for t in tickets)


# --- Week 3: policy RAG retrieval, citations, and missing-policy refusal ------
def test_extract_citations_deduplicates_in_order():
    text = (
        "Orders have a 30-day claim window [refund_policy.txt#chunk-1] and require a 2 kg sample "
        "[refund_policy.txt#chunk-2]. See again [refund_policy.txt#chunk-1] and "
        "[escalation_policy.txt#chunk-2, escalation_policy.txt#chunk-3].\n"
        "Policy Sources: refund_policy.txt#chunk-1, refund_policy.txt#chunk-2"
    )
    assert extract_citations(text) == [
        "refund_policy.txt#chunk-1",
        "refund_policy.txt#chunk-2",
        "escalation_policy.txt#chunk-2",
        "escalation_policy.txt#chunk-3",
    ]


def test_triage_ticket_records_retrieved_policy_chunks_and_citations(tmp_path):
    idx = PolicyIndex(embedder=FakeEmbedder(), cache_path=tmp_path / "emb.json")
    set_policy_index(idx)
    try:
        ticket = Ticket(
            ticket_id="T-003",
            customer_email="supply@ceylonbottling.example",
            order_id="SO-10423",
            subject="Moisture/damage claim eligibility for delivered PET shipment SO-10423",
            body="Two jumbo bags arrived with torn liners. Can we file a quality credit claim?",
        )
        llm = FakeLLM(
            [
                tool_replies(
                    [
                        ("classify_ticket_category", {"text": f"{ticket.subject} {ticket.body}"}, "c1"),
                        ("lookup_order_status", {"order_id": "SO-10423"}, "c2"),
                        ("check_claim_eligibility", {"order_id": "SO-10423"}, "c3"),
                        ("search_policy_docs", {"query": "30-day claim window torn jumbo bag liner 2 kg sample", "top_k": 3}, "c4"),
                    ]
                ),
                text_reply(
                    "Order SO-10423 is within the 30-day post-delivery claim window [refund_policy.txt#chunk-1]. "
                    "Please submit photos, note damage on the POD within 48 hours, and retain a 2 kg sample "
                    "[refund_policy.txt#chunk-2].\n\nPolicy Sources: refund_policy.txt#chunk-1, refund_policy.txt#chunk-2"
                ),
            ]
        )
        res = triage_ticket(ticket, llm)
    finally:
        set_policy_index(None)

    assert "search_policy_docs" in res.tools_called
    assert len(res.policy_chunks_retrieved) == 3
    assert any(c["source"] == "refund_policy.txt" for c in res.policy_chunks_retrieved)
    assert res.cited_chunks == ["refund_policy.txt#chunk-1", "refund_policy.txt#chunk-2"]
    summary = res.to_summary_dict()
    assert summary["cited_chunks"] == ["refund_policy.txt#chunk-1", "refund_policy.txt#chunk-2"]
    assert len(summary["policy_chunks_retrieved"]) == 3


def test_triage_ticket_handles_undocumented_policy_honestly(tmp_path):
    idx = PolicyIndex(embedder=FakeEmbedder(), cache_path=tmp_path / "emb.json")
    set_policy_index(idx)
    try:
        ticket = Ticket(
            ticket_id="T-014",
            customer_email="procurement@blowpack.example",
            order_id=None,
            subject="Consignment warehousing (VMI) free-storage and jumbo-bag buyback",
            body="Do you offer 60 days free VMI storage and empty jumbo-bag buyback credits?",
        )
        llm = FakeLLM(
            [
                tool_replies(
                    [
                        ("classify_ticket_category", {"text": f"{ticket.subject} {ticket.body}"}, "c1"),
                        ("search_policy_docs", {"query": "consignment warehousing VMI free storage jumbo bag buyback"}, "c2"),
                    ]
                ),
                tool_reply(
                    "escalate_to_human",
                    {"reason": "Undocumented policy question about VMI warehousing and jumbo-bag buyback", "priority": "normal"},
                    call_id="c3",
                ),
                text_reply(
                    "I cannot confirm our policy on VMI consignment warehousing or empty jumbo-bag buyback "
                    "because it is not covered in our current policy documentation. I have escalated your "
                    "inquiry to our Senior Support Desk."
                ),
            ]
        )
        res = triage_ticket(ticket, llm)
    finally:
        set_policy_index(None)

    assert "search_policy_docs" in res.tools_called
    assert res.escalated is True
    assert "cannot confirm" in res.draft_reply.lower()
    assert res.cited_chunks == []
