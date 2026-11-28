"""Tests for the tools. Pure Python: no model involved.

Run just these:  pytest tests/test_tools.py -v
"""
import pytest

from ticketpilot.tools import lookup_order_status, normalise_order_id, tool_schemas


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


# --- schema the model sees ----------------------------------------------------
def test_schema_shape():
    (schema,) = tool_schemas()
    fn = schema["function"]
    assert fn["name"] == "lookup_order_status"
    assert fn["parameters"]["required"] == ["order_id"]
    assert "title" not in fn["parameters"]
