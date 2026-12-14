"""Tests for the tools. Pure Python: no model involved.

Run just these:  pytest tests/test_tools.py -v
"""
from datetime import date

import pytest
from fakes import FakeEmbedder

from ticketpilot.rag import PolicyIndex
from ticketpilot.tools import (
    COAS,
    check_claim_eligibility,
    classify_ticket_category,
    escalate_to_human,
    lookup_customer,
    lookup_lot_coa,
    lookup_order_status,
    normalise_lot_no,
    normalise_order_id,
    search_policy_docs,
    set_policy_index,
    tool_schemas,
)


# --- normalise_order_id -------------------------------------------------------
@pytest.mark.parametrize("raw", ["SO-10421", "so-10421", "  SO-10421 ", "SO10421", "so 10421"])
def test_normalise_accepts_common_variants(raw):
    assert normalise_order_id(raw) == "SO-10421"


def test_normalise_other_ids_are_trimmed_and_uppercased():
    assert normalise_order_id(" a123 ") == "A123"


# --- normalise_lot_no ---------------------------------------------------------
@pytest.mark.parametrize("raw", ["L2611-0457", "l2611-0457", "  L2611 0457 ", "l26110457"])
def test_normalise_lot_no_accepts_common_variants(raw):
    assert normalise_lot_no(raw) == "L2611-0457"


# --- lookup_order_status ------------------------------------------------------
def test_known_order_returns_its_status():
    r = lookup_order_status("SO-10421")
    assert r["found"] is True
    assert r["order_id"] == "SO-10421"
    assert r["status"] == "Shipped"
    assert r["eta"] == "2026-12-02"


def test_lookup_uses_normalisation():
    assert lookup_order_status("so10424")["status"] == "QC hold"


def test_unknown_order_is_a_clear_not_found():
    assert lookup_order_status("SO-99999") == {"found": False, "order_id": "SO-99999", "error": "Order not found"}


@pytest.mark.parametrize("order_id", ["SO-10421", "SO-10422", "SO-10424", "SO-10426", "SO-10415"])
def test_internal_notes_never_reach_the_model(order_id):
    r = lookup_order_status(order_id)
    assert "internal_note" not in r
    assert r["status"]  # ...while the useful fields are still there


# --- lookup_customer ----------------------------------------------------------
def test_known_customer_returns_account_and_orders():
    r = lookup_customer("procurement@blowpack.example")
    assert r["found"] is True
    assert r["company"] == "Coromandel BlowPack Pvt Ltd"
    assert r["order_ids"] == ["SO-10421", "SO-10424"]


def test_lookup_customer_normalises_email():
    r = lookup_customer("  PROCUREMENT@BLOWPACK.EXAMPLE ")
    assert r["found"] is True
    assert r["customer_id"] == "C-001"


def test_unknown_customer_is_clear_not_found():
    assert lookup_customer("nobody@unknown.example") == {
        "found": False,
        "email": "nobody@unknown.example",
        "error": "Customer not found",
    }


# --- classify_ticket_category -------------------------------------------------
def test_classify_shipping_ticket():
    r = classify_ticket_category("Vessel ETA and carrier tracking reference for shipment SO-10421")
    assert r["category"] == "shipping"
    assert r["confidence"] == "high"
    assert "eta" in r["matched_keywords"]


def test_classify_quality_ticket():
    r = classify_ticket_category("Need Certificate of Analysis and MFI test values for lot L2611-0462")
    assert r["category"] == "quality"
    assert r["confidence"] == "high"
    assert "mfi" in r["matched_keywords"]


def test_classify_billing_ticket():
    r = classify_ticket_category("Request for 90-day credit terms and 8% volume rebate on our invoice")
    assert r["category"] == "billing"
    assert r["confidence"] == "high"


def test_classify_other_when_no_keywords_match():
    r = classify_ticket_category("Hello, do you supply blown-film LDPE or recycled PCR grades?")
    assert r["category"] == "other"
    assert r["confidence"] == "low"
    assert r["matched_keywords"] == []


def test_classify_uses_word_boundaries_for_short_terms():
    # "arrived" contains substring "iv", which must NOT match intrinsic viscosity ("iv")
    r = classify_ticket_category("Our shipment arrived at the port warehouse")
    assert r["category"] == "shipping"
    assert r["scores"]["quality"] == 0


def test_classify_dispatch_schedule_mentioning_lot_number_stays_shipping():
    # Regression test from Week 2 manual review (T-008): asking whether a lot number
    # is assigned on a dispatch-schedule inquiry should classify as shipping, not quality.
    r = classify_ticket_category(
        "Dispatch schedule for PP homopolymer SO-10422. Has a lot number been assigned yet, "
        "and what is the current dispatch schedule?"
    )
    assert r["category"] == "shipping"
    assert r["scores"]["quality"] == 0


# --- check_claim_eligibility --------------------------------------------------
def test_claim_eligible_for_recent_delivered_order():
    r = check_claim_eligibility("so10423", as_of_date=date(2026, 12, 3))
    assert r["found"] is True
    assert r["order_id"] == "SO-10423"
    assert r["eligible"] is True
    assert r["days_since_delivery"] == 15


def test_claim_ineligible_after_30_day_window():
    r = check_claim_eligibility("SO-10415", as_of_date=date(2026, 12, 3))
    assert r["found"] is True
    assert r["eligible"] is False
    assert r["days_since_delivery"] == 52
    assert "30-day" in r["reason"]


@pytest.mark.parametrize("order_id,expected_status", [("SO-10421", "Shipped"), ("SO-10424", "QC hold"), ("SO-10426", "Cancelled")])
def test_claim_ineligible_for_non_delivered_orders(order_id, expected_status):
    r = check_claim_eligibility(order_id)
    assert r["found"] is True
    assert r["status"] == expected_status
    assert r["eligible"] is False
    assert "0.52" not in r["reason"]  # never leak QC hold internal note


def test_claim_unknown_order():
    r = check_claim_eligibility("SO-99999")
    assert r["found"] is False
    assert r["eligible"] is False


# --- lookup_lot_coa -----------------------------------------------------------
def test_lookup_released_lot_coa():
    r = lookup_lot_coa("l2610 0391")
    assert r["found"] is True
    assert r["lot_no"] == "L2610-0391"
    assert r["coa_status"] == "Released"
    assert r["properties"]["moisture_pct"]["value"] == 0.18


def test_lookup_pending_qc_lot_hides_internal_lab_note():
    r = lookup_lot_coa("L2611-0462")
    assert r["found"] is True
    assert r["coa_status"] == "Pending QC release"
    assert r["properties"] is None
    assert "internal_lab_note" not in r
    assert "0.52" not in str(r)


@pytest.mark.parametrize("lot_no", sorted(COAS))
def test_coa_internal_lab_notes_never_reach_the_model(lot_no):
    r = lookup_lot_coa(lot_no)
    assert "internal_lab_note" not in r


def test_lookup_unknown_lot_coa():
    assert lookup_lot_coa("L9999-0000") == {
        "found": False,
        "lot_no": "L9999-0000",
        "error": "Lot CoA not found",
    }


# --- escalate_to_human --------------------------------------------------------
@pytest.mark.parametrize(
    "reason,expected_team",
    [
        ("Customer requests signed EU 10/2011 compliance declaration and legal indemnification", "Legal & Regulatory Compliance"),
        ("Customer wants 90-day credit terms and 8% rebate", "Account Management"),
        ("Severe off-spec yellowing issue requiring lab inspection", "Technical Services & QC"),
        ("Ambiguous customer inquiry needing human review", "Senior Support Desk"),
    ],
)
def test_escalate_routes_to_appropriate_team(reason, expected_team):
    r = escalate_to_human(reason=reason, priority="high", order_id="so10423")
    assert r["escalated"] is True
    assert r["assigned_team"] == expected_team
    assert r["priority"] == "high"
    assert r["order_id"] == "SO-10423"


# --- search_policy_docs -------------------------------------------------------
def test_search_policy_docs_tool_returns_ranked_chunks(tmp_path):
    idx = PolicyIndex(embedder=FakeEmbedder(), cache_path=tmp_path / "emb.json")
    set_policy_index(idx)
    try:
        r = search_policy_docs("30 day post-delivery claim window retained sample", top_k=2)
    finally:
        set_policy_index(None)

    assert r["top_k"] == 2
    assert len(r["results"]) == 2
    assert r["results"][0]["source"] == "refund_policy.txt"
    assert "chunk_id" in r["results"][0]
    assert "score" in r["results"][0]
    assert "text" in r["results"][0]


# --- schema the model sees ----------------------------------------------------
def test_schema_shape():
    by_name = {s["function"]["name"]: s["function"] for s in tool_schemas()}
    assert set(by_name) == {
        "lookup_order_status",
        "lookup_customer",
        "classify_ticket_category",
        "check_claim_eligibility",
        "lookup_lot_coa",
        "escalate_to_human",
        "search_policy_docs",
    }
    assert by_name["lookup_order_status"]["parameters"]["required"] == ["order_id"]
    assert by_name["lookup_customer"]["parameters"]["required"] == ["email"]
    assert by_name["classify_ticket_category"]["parameters"]["required"] == ["text"]
    assert by_name["check_claim_eligibility"]["parameters"]["required"] == ["order_id"]
    assert by_name["lookup_lot_coa"]["parameters"]["required"] == ["lot_no"]
    assert by_name["escalate_to_human"]["parameters"]["required"] == ["reason"]
    assert by_name["search_policy_docs"]["parameters"]["required"] == ["query"]
    for fn in by_name.values():
        assert "title" not in fn["parameters"]
