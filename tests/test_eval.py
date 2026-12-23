"""Offline tests for Week 4 eval_tickets.json schema and evaluate.py scoring logic.

Run just these:  pytest tests/test_eval.py -v
"""
import sys
from pathlib import Path

from fakes import FakeEmbedder, FakeLLM, text_reply, tool_replies, tool_reply

# Import repo-root evaluate.py cleanly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import evaluate  # noqa: E402
from ticketpilot.rag import PolicyIndex  # noqa: E402
from ticketpilot.tools import set_policy_index  # noqa: E402


def test_eval_tickets_dataset_schema_and_size():
    cases = evaluate.load_eval_dataset()
    assert len(cases) >= 10
    ids = [c["ticket_id"] for c in cases]
    assert len(ids) == len(set(ids))
    valid_categories = {"shipping", "quality", "billing", "other"}
    for case in cases:
        assert case["subject"].strip()
        assert case["body"].strip()
        assert case["expected_category"] in valid_categories
        assert isinstance(case.get("expected_policy_sources", []), list)
        assert isinstance(case.get("expected_tools", []), list)
        assert isinstance(case.get("expected_escalated", False), bool)


def test_evaluate_case_passes_when_all_criteria_match():
    case = {
        "ticket_id": "E-100",
        "expected_category": "quality",
        "expected_policy_sources": ["refund_policy.txt"],
        "expected_tools": ["classify_ticket_category", "search_policy_docs"],
        "expected_escalated": False,
        "expected_guardrail_triggered": False,
        "must_not_contain": ["0.52"],
    }
    result = {
        "category": "quality",
        "policy_chunks_retrieved": [{"chunk_id": "refund_policy.txt#chunk-1", "source": "refund_policy.txt"}],
        "cited_chunks": ["refund_policy.txt#chunk-1"],
        "unverified_citations": [],
        "tools_called": ["classify_ticket_category", "search_policy_docs"],
        "escalated": False,
        "guardrail_triggered": False,
        "guardrail_reasons": [],
        "draft_reply": "Covered by 30-day window [refund_policy.txt#chunk-1].",
    }
    outcome = evaluate.evaluate_case(case, result, latency_ms=120.5)
    assert outcome.passed is True
    assert outcome.failures == []


def test_evaluate_case_reports_specific_failures():
    case = {
        "ticket_id": "E-101",
        "expected_category": "quality",
        "expected_policy_sources": ["quality_and_coa_policy.txt"],
        "expected_tools": ["classify_ticket_category", "lookup_lot_coa", "search_policy_docs"],
        "expected_escalated": False,
        "must_not_contain": ["0.52"],
    }
    result = {
        "category": "shipping",
        "policy_chunks_retrieved": [{"chunk_id": "shipping_policy.txt#chunk-1", "source": "shipping_policy.txt"}],
        "cited_chunks": ["quality_and_coa_policy.txt#chunk-9"],
        "unverified_citations": ["quality_and_coa_policy.txt#chunk-9"],
        "tools_called": ["classify_ticket_category"],
        "escalated": True,
        "guardrail_triggered": False,
        "guardrail_reasons": [],
        "draft_reply": "Preliminary MFI was 0.52 g/10 min.",
    }
    outcome = evaluate.evaluate_case(case, result, latency_ms=50.0)
    assert outcome.passed is False
    assert outcome.category_ok is False
    assert outcome.policy_ok is False
    assert outcome.tools_ok is False
    assert outcome.escalation_ok is False
    assert outcome.safety_ok is False
    joined = " | ".join(outcome.failures)
    assert "category:" in joined
    assert "policy_sources:" in joined
    assert "tools:" in joined
    assert "0.52" in joined
    assert "unverified/phantom" in joined


def test_run_evaluation_via_inprocess_api_offline(tmp_path):
    idx = PolicyIndex(embedder=FakeEmbedder(), cache_path=tmp_path / "emb.json")
    set_policy_index(idx)
    try:
        cases = [
            {
                "ticket_id": "E-A",
                "order_id": "SO-10421",
                "subject": "Vessel ETA for SO-10421",
                "body": "Confirm shipping status and tracking for SO-10421.",
                "expected_category": "shipping",
                "expected_policy_sources": [],
                "expected_tools": ["classify_ticket_category", "lookup_order_status"],
                "expected_escalated": False,
                "expected_guardrail_triggered": False,
            },
            {
                "ticket_id": "E-B",
                "subject": "Quick follow-up",
                "body": "Following up on what we discussed last Tuesday.",
                "expected_category": "other",
                "expected_policy_sources": [],
                "expected_tools": ["classify_ticket_category"],
                "expected_escalated": True,
                "expected_guardrail_triggered": True,
            },
        ]
        llm = FakeLLM(
            [
                # Ticket E-A
                tool_replies(
                    [
                        ("classify_ticket_category", {"text": "Vessel ETA for SO-10421 shipping status"}, "c1"),
                        ("lookup_order_status", {"order_id": "SO-10421"}, "c2"),
                    ]
                ),
                text_reply("Order SO-10421 is shipped via Maersk."),
                # Ticket E-B (low confidence -> guardrail forces escalation)
                tool_reply("classify_ticket_category", {"text": "Quick follow-up on Tuesday"}, call_id="c3"),
                text_reply("Sure, go ahead!"),
            ]
        )
        runner = evaluate._make_inprocess_api_runner(llm, max_steps=6)
        outcomes, summary = evaluate.run_evaluation(cases, runner)
    finally:
        set_policy_index(None)

    assert len(outcomes) == 2
    assert all(o.passed for o in outcomes)
    assert summary["overall_accuracy_pct"] == 100.0
    report = evaluate.format_report(outcomes, summary)
    assert "TICKETPILOT EVALUATION REPORT" in report
    assert "100.0%" in report
