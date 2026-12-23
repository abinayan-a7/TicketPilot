"""Offline tests for Week 4 safety guardrails, output sanitization, and rate limiting.

Run just these:  pytest tests/test_guardrails.py -v
"""
import time

import pytest
from fakes import FakeLLM, text_reply, tool_reply

from ticketpilot.agent import Ticket, triage_ticket
from ticketpilot.guardrails import (
    SlidingWindowRateLimiter,
    find_unverified_citations,
    is_policy_related,
    sanitize_draft_reply,
)


# --- is_policy_related --------------------------------------------------------
@pytest.mark.parametrize(
    "subject,body",
    [
        ("Refund window", "Can we request a refund for SO-10415?"),
        ("Incoterms question", "Under CIF Chennai, who pays marine insurance?"),
        ("PET drying", "What pre-drying temperature is recommended for MP-PET B80?"),
        ("Compliance letter", "Need signed EU 10/2011 food-contact declaration."),
        ("Bag buyback", "Do you offer VMI consignment storage or empty bag buyback?"),
    ],
)
def test_is_policy_related_detects_policy_topics(subject, body):
    assert is_policy_related(subject, body) is True


def test_is_policy_related_false_for_generic_follow_up():
    assert is_policy_related("Following up", "Hi, just checking in on last Tuesday's call.") is False


# --- sanitize_draft_reply & unverified citations ------------------------------
def test_sanitize_draft_reply_strips_tool_brackets_but_keeps_policy_citations():
    raw = (
        "Order SO-10423 is delivered [lookup_order_status] and eligible within the 30-day claim window "
        "[refund_policy.txt#chunk-1] [check_claim_eligibility].\n\n"
        "Policy Sources: refund_policy.txt#chunk-1"
    )
    cleaned, changed = sanitize_draft_reply(raw)
    assert changed is True
    assert "[lookup_order_status]" not in cleaned
    assert "[check_claim_eligibility]" not in cleaned
    assert "[refund_policy.txt#chunk-1]" in cleaned


def test_sanitize_draft_reply_strips_bare_tool_names_from_policy_sources_footer():
    # Regression test from Week 4 eval_v1 (E-003): model appended check_claim_eligibility to Policy Sources.
    raw = (
        "Eligible within 30 days [refund_policy.txt#chunk-2].\n\n"
        "Policy Sources: refund_policy.txt#chunk-2, check_claim_eligibility"
    )
    cleaned, changed = sanitize_draft_reply(raw)
    assert changed is True
    assert "check_claim_eligibility" not in cleaned
    assert cleaned.endswith("Policy Sources: refund_policy.txt#chunk-2")


def test_find_unverified_citations_flags_phantom_chunks():
    retrieved = [{"chunk_id": "refund_policy.txt#chunk-1", "source": "refund_policy.txt"}]
    cited = ["refund_policy.txt#chunk-1", "shipping_policy.txt#chunk-9"]
    assert find_unverified_citations(cited, retrieved) == ["shipping_policy.txt#chunk-9"]


# --- triage_ticket guardrail integration --------------------------------------
def test_low_confidence_ticket_forces_human_escalation():
    ticket = Ticket(
        ticket_id="G-001",
        subject="Following up on last Tuesday",
        body="Hi there, are we all set to go ahead with the usual arrangement?",
    )
    llm = FakeLLM(
        [
            tool_reply("classify_ticket_category", {"text": f"{ticket.subject} {ticket.body}"}),
            text_reply("Sure, everything looks good to go!"),
        ]
    )

    res = triage_ticket(ticket, llm)
    assert res.category == "other"
    assert res.category_confidence == "low"
    assert res.escalated is True
    assert res.escalation_team == "Senior Support Desk"
    assert res.guardrail_triggered is True
    assert "low_category_confidence" in res.guardrail_reasons
    # Must NOT return the model's ungrounded guess
    assert "everything looks good to go" not in res.draft_reply.lower()
    assert "escalated" in res.draft_reply.lower()


def test_zero_tools_on_policy_ticket_forces_human_escalation():
    ticket = Ticket(
        ticket_id="G-002",
        subject="Refund policy deadline question",
        body="How many days after delivery can we file a quality refund claim?",
    )
    # Model skips all tools and tries to answer from memory
    llm = FakeLLM([text_reply("You have 90 days to file a refund claim.")])

    res = triage_ticket(ticket, llm)
    assert res.tools_called == []
    assert res.escalated is True
    assert res.guardrail_triggered is True
    assert "zero_tools_on_policy_ticket" in res.guardrail_reasons
    assert "90 days" not in res.draft_reply


def test_step_limit_reached_triggers_guardrail_escalation():
    ticket = Ticket(
        ticket_id="G-003",
        subject="Shipping status for SO-10421",
        body="Where is SO-10421?",
    )
    llm = FakeLLM(
        [
            tool_reply("classify_ticket_category", {"text": "Shipping status for SO-10421"}),
            tool_reply("lookup_order_status", {"order_id": "SO-10421"}),
            tool_reply("lookup_order_status", {"order_id": "SO-10421"}),
        ]
    )

    res = triage_ticket(ticket, llm, max_steps=2)
    assert res.hit_step_limit is True
    assert res.escalated is True
    assert res.guardrail_triggered is True
    assert "step_limit_reached" in res.guardrail_reasons


def test_guardrail_preserves_already_escalated_honest_reply():
    ticket = Ticket(
        ticket_id="G-004",
        subject="Consignment VMI warehousing program",
        body="Do you offer 60 days free consignment storage?",
    )
    llm = FakeLLM(
        [
            tool_reply("classify_ticket_category", {"text": f"{ticket.subject} {ticket.body}"}),
            tool_reply(
                "escalate_to_human",
                {"reason": "Undocumented VMI consignment policy inquiry", "priority": "normal"},
            ),
            text_reply(
                "I cannot confirm our policy on VMI consignment storage because it is not covered "
                "in our current policy documentation."
            ),
        ]
    )

    res = triage_ticket(ticket, llm)
    assert res.escalated is True
    assert res.guardrail_triggered is True
    assert "cannot confirm" in res.draft_reply.lower()


# --- SlidingWindowRateLimiter -------------------------------------------------
def test_rate_limiter_enforces_limit_and_resets():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=0.15)

    assert limiter.check("127.0.0.1") == (True, 0)
    assert limiter.check("127.0.0.1") == (True, 0)
    allowed, retry_after = limiter.check("127.0.0.1")
    assert allowed is False
    assert retry_after >= 1

    # Different client IP is unaffected
    assert limiter.check("10.0.0.2") == (True, 0)

    # After window elapses, original client is allowed again
    time.sleep(0.18)
    assert limiter.check("127.0.0.1") == (True, 0)


def test_rate_limiter_disabled_when_max_requests_zero():
    limiter = SlidingWindowRateLimiter(max_requests=0, window_seconds=60.0)
    for _ in range(10):
        assert limiter.check("127.0.0.1") == (True, 0)
