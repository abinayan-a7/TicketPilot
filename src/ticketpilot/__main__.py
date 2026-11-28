"""Command line:

    python -m ticketpilot "Where is order SO-10421?"          # readable trace
    python -m ticketpilot "Where is order SO-10421?" --raw    # also print every raw API response
"""
from __future__ import annotations

import argparse
import json
import sys

from dotenv import load_dotenv
from openai import APIError

from .agent import run_agent
from .llm import LLMConfigError, OpenAICompatLLM
from .trace import Tracer


def print_raw(response: dict) -> None:
    print("\n----- raw API response -----")
    print(json.dumps(response, indent=2))
    print("----------------------------")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ticketpilot", description="Ask TicketPilot a customer question.")
    parser.add_argument("query", nargs="+", help="the customer's message")
    parser.add_argument("--raw", action="store_true", help="print every raw API response")
    parser.add_argument("--trace", default="traces/runs.jsonl", help="JSONL trace file ('' to disable)")
    args = parser.parse_args(argv)

    load_dotenv()
    try:
        llm = OpenAICompatLLM(raw_hook=print_raw if args.raw else None)
    except LLMConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 2

    try:
        result = run_agent(" ".join(args.query), llm, tracer=Tracer(args.trace or None, echo=True))
    except APIError as e:
        print(f"LLM API error ({type(e).__name__}): {e}", file=sys.stderr)
        return 3
    return 1 if result.hit_step_limit else 0


if __name__ == "__main__":
    raise SystemExit(main())
