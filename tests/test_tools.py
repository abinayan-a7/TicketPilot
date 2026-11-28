"""Tests for the tools. Pure Python: no model involved.

Run just these:  pytest tests/test_tools.py -v
"""
import pytest

from ticketpilot.tools import lookup_customer, lookup_order_status, normalise_order_id, tool_schemas


# --- normalise_order_id -------------------------------------------------------
@pytest.mark.parametrize("raw", ["SO-10421", "so-10421", "  SO-10421 ", "SO10421", "so 10421"])
def test_normalise_accepts_common_variants(raw):
    assert normalise_order_id(raw) == "SO-10421"


def test_normalise_other_ids_are_trimmed_and_uppercased():
    assert normalise_order_id(" a123 ") == "A123"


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


@pytest.mark.parametrize("order_id", ["SO-10421", "SO-10422", "SO-10424", "SO-10426"])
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


# --- schema the model sees ----------------------------------------------------
def test_schema_shape():
    by_name = {s["function"]["name"]: s["function"] for s in tool_schemas()}
    assert set(by_name) == {"lookup_order_status", "lookup_customer"}
    assert by_name["lookup_order_status"]["parameters"]["required"] == ["order_id"]
    assert by_name["lookup_customer"]["parameters"]["required"] == ["email"]
    for fn in by_name.values():
        assert "title" not in fn["parameters"]
