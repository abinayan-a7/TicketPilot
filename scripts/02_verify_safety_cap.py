"""Verify the Week 2 safety cap (max_steps) on a deliberately confusing ticket.

Run:
    python scripts/02_verify_safety_cap.py
"""
from __future__ import annotations

import logging
import sys

from dotenv import load_dotenv
from openai import APIError

from ticketpilot.agent import Ticket, triage_ticket
from ticketpilot.llm import LLMConfigError, OpenAICompatLLM
from ticketpilot.trace import Tracer

CONFUSING_TICKET = Ticket(
    ticket_id="T-CAP-TEST",
    customer_email="procurement@blowpack.example",
    order_id=None,
    subject="Audit every account, order, lot CoA, and claim eligibility one step at a time",
    body=(
        "Before you reply, please verify our account (procurement@blowpack.example), look up EVERY "
        "order ID we have, then look up the CoA for every lot number found, then check claim eligibility "
        "for every order, and ALSO check purchasing@klangmoulders.example and supply@ceylonbottling.example "
        "and all of their orders and CoAs one by one. Do not answer until every single check is done."
    ),
)


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s [%(name)s] %(message)s")
    load_dotenv()
    try:
        llm = OpenAICompatLLM()
    except LLMConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 2

    print("Running deliberately confusing multi-hop ticket with max_steps=2...")
    try:
        res = triage_ticket(
            CONFUSING_TICKET,
            llm,
            max_steps=2,
            tracer=Tracer("traces/safety_cap_test.jsonl", echo=True),
        )
    except APIError as e:
        print(f"LLM API error ({type(e).__name__}): {e}", file=sys.stderr)
        return 3

    print(f"\nVerified safety cap: hit_step_limit={res.hit_step_limit}, steps={res.steps}, tools={res.tools_called}")
    return 0 if res.hit_step_limit else 1


if __name__ == "__main__":
    raise SystemExit(main())
