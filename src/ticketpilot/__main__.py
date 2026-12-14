"""Command line:

    # Single customer message (Week 1)
    python -m ticketpilot "Where is order SO-10421?"
    python -m ticketpilot "Where is order SO-10421?" --raw

    # Batch triage over sample tickets (Week 2)
    python -m ticketpilot --batch
    python -m ticketpilot --batch --ticket T-003
    python -m ticketpilot --batch --out traces/triage_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError

from .agent import TriageResult, load_tickets, run_agent, triage_ticket
from .llm import LLMConfigError, OpenAICompatLLM
from .trace import Tracer


def print_raw(response: dict) -> None:
    print("\n----- raw API response -----")
    print(json.dumps(response, indent=2))
    print("----------------------------")


def print_triage_result(res: TriageResult, show_chunks: bool = False) -> None:
    tools_str = ", ".join(res.tools_called) if res.tools_called else "(none)"
    esc_str = f"YES -> {res.escalation_team}" if res.escalated else "no"
    cap_str = " [HIT STEP LIMIT]" if res.hit_step_limit else ""
    print(f"\n{'=' * 72}")
    print(f"[{res.ticket_id}] {res.subject}")
    print(f"  Category  : {res.category} (confidence: {res.category_confidence})")
    print(f"  Tools     : {tools_str} ({res.steps} rounds){cap_str}")
    if res.policy_chunks_retrieved:
        chunks_str = ", ".join(
            f"{c['chunk_id']} ({c['score']:.3f})" for c in res.policy_chunks_retrieved
        )
        print(f"  Policy KB : {chunks_str}")
    if res.cited_chunks:
        print(f"  Cited     : {', '.join(res.cited_chunks)}")
    print(f"  Escalated : {esc_str}")
    if res.escalation_reason:
        print(f"  Esc reason: {res.escalation_reason}")
    if show_chunks and res.policy_chunks_retrieved:
        print("  Retrieved policy chunks:")
        for c in res.policy_chunks_retrieved:
            snippet = " ".join(c.get("text", "").split())
            if len(snippet) > 180:
                snippet = snippet[:177] + "..."
            print(f"    - [{c['chunk_id']}] (score={c['score']:.3f}): {snippet}")
    print("  Draft reply:")
    for line in res.draft_reply.strip().splitlines():
        print(f"    {line}")


def print_batch_summary(results: list[TriageResult]) -> None:
    total = len(results)
    categories = Counter(r.category for r in results)
    multi_tool = sum(1 for r in results if len(set(r.tools_called)) >= 2)
    used_rag = sum(1 for r in results if "search_policy_docs" in r.tools_called)
    with_cites = sum(1 for r in results if r.cited_chunks)
    escalated = sum(1 for r in results if r.escalated)
    capped = sum(1 for r in results if r.hit_step_limit)

    print(f"\n{'=' * 72}")
    print("BATCH TRIAGE SUMMARY")
    print(f"  Tickets processed  : {total}")
    print(f"  Categories         : {dict(sorted(categories.items()))}")
    print(f"  Multi-tool tickets : {multi_tool}/{total}")
    print(f"  Used policy RAG    : {used_rag}/{total}")
    print(f"  Replies w/ cites   : {with_cites}/{total}")
    print(f"  Escalated to human : {escalated}/{total} ({(escalated / total * 100):.1f}%)" if total else "  Escalated: 0")
    print(f"  Hit safety cap     : {capped}/{total}")
    print("=" * 72)


def run_batch(
    llm: OpenAICompatLLM,
    tickets_path: str | None,
    ticket_id: str | None,
    limit: int | None,
    max_steps: int,
    trace_path: str | None,
    out_path: str | None,
    delay: float,
    echo_trace: bool,
    show_chunks: bool = False,
) -> int:
    tickets = load_tickets(tickets_path)
    if ticket_id:
        tickets = [t for t in tickets if t.ticket_id.upper() == ticket_id.upper()]
        if not tickets:
            print(f"Ticket '{ticket_id}' not found.", file=sys.stderr)
            return 2
    if limit is not None:
        tickets = tickets[:limit]

    tracer = Tracer(trace_path or None, echo=echo_trace)
    results: list[TriageResult] = []

    for idx, ticket in enumerate(tickets):
        if idx > 0 and delay > 0:
            time.sleep(delay)
        res = triage_ticket(ticket, llm, max_steps=max_steps, tracer=tracer)
        results.append(res)
        print_triage_result(res, show_chunks=show_chunks)

    print_batch_summary(results)

    if out_path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = [r.to_summary_dict() for r in results]
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved triage report to {target}")

    return 1 if any(r.hit_step_limit for r in results) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ticketpilot", description="TicketPilot B2B polymer support triage agent.")
    parser.add_argument("query", nargs="*", help="single customer message (omit when using --batch)")
    parser.add_argument("--batch", nargs="?", const="__default__", default=None, help="run batch triage over tickets JSON (default: data/tickets.json)")
    parser.add_argument("--ticket", default=None, help="filter batch mode to a single ticket_id (e.g. T-003)")
    parser.add_argument("--limit", type=int, default=None, help="limit number of tickets in batch mode")
    parser.add_argument("--max-steps", type=int, default=6, help="safety cap on LLM tool-calling rounds (default: 6)")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to pause between batch tickets (for API rate limits)")
    parser.add_argument("--out", default=None, help="write batch triage summary JSON to this path")
    parser.add_argument("--show-chunks", action="store_true", help="print retrieved policy chunk snippets alongside each draft reply")
    parser.add_argument("--quiet-trace", action="store_true", help="suppress per-step tool trace lines in batch mode")
    parser.add_argument("--raw", action="store_true", help="print every raw API response")
    parser.add_argument("--trace", default="traces/runs.jsonl", help="JSONL trace file ('' to disable)")
    args = parser.parse_args(argv)

    if args.batch is None and not args.query:
        parser.error("Provide a customer query or pass --batch.")

    load_dotenv()
    try:
        llm = OpenAICompatLLM(raw_hook=print_raw if args.raw else None)
    except LLMConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 2

    try:
        if args.batch is not None:
            tickets_path = None if args.batch == "__default__" else args.batch
            return run_batch(
                llm=llm,
                tickets_path=tickets_path,
                ticket_id=args.ticket,
                limit=args.limit,
                max_steps=args.max_steps,
                trace_path=args.trace or None,
                out_path=args.out,
                delay=args.delay,
                echo_trace=not args.quiet_trace,
                show_chunks=args.show_chunks,
            )

        result = run_agent(
            " ".join(args.query),
            llm,
            max_steps=args.max_steps,
            tracer=Tracer(args.trace or None, echo=True),
        )
    except APIError as e:
        print(f"LLM API error ({type(e).__name__}): {e}", file=sys.stderr)
        return 3
    return 1 if result.hit_step_limit else 0


if __name__ == "__main__":
    raise SystemExit(main())
