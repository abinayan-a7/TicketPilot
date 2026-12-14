"""Verify Week 3 RAG deliverables end-to-end:
  1. Hash-keyed embedding cache is reused on re-run (0 document re-embeddings).
  2. A refund/claim ticket (T-003) cites real rules from refund_policy.txt.
  3. An undocumented policy ticket (T-014) gives an honest 'cannot confirm' reply.

Run:
    python scripts/03_verify_rag_cache.py
"""
from __future__ import annotations

import sys

from dotenv import load_dotenv
from openai import APIError

from ticketpilot.agent import load_tickets, triage_ticket
from ticketpilot.llm import LLMConfigError, OpenAICompatEmbedder, OpenAICompatLLM
from ticketpilot.rag import PolicyIndex
from ticketpilot.tools import set_policy_index
from ticketpilot.trace import Tracer


def main() -> int:
    load_dotenv()
    try:
        embedder = OpenAICompatEmbedder()
        llm = OpenAICompatLLM()
    except LLMConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 2

    print("1) Checking hash-keyed embedding cache reuse...")
    try:
        idx_first = PolicyIndex(embedder=embedder)
        stats_first = idx_first.ensure_indexed()
        print(
            f"   Pass 1: total_chunks={stats_first.total_chunks}, "
            f"cache_hits={stats_first.cache_hits}, cache_misses={stats_first.cache_misses}, "
            f"cache={stats_first.cache_path}"
        )

        # Brand-new PolicyIndex reading the same JSON cache file must incur 0 cache misses
        idx_second = PolicyIndex(embedder=embedder)
        stats_second = idx_second.ensure_indexed()
        print(
            f"   Pass 2: total_chunks={stats_second.total_chunks}, "
            f"cache_hits={stats_second.cache_hits}, cache_misses={stats_second.cache_misses}"
        )
    except APIError as e:
        print(f"Embedding API error ({type(e).__name__}): {e}", file=sys.stderr)
        return 3

    cache_ok = stats_second.cache_misses == 0 and stats_second.cache_hits == stats_second.total_chunks
    print(f"   Cache reuse verified: {cache_ok}")

    set_policy_index(idx_second)
    tickets_by_id = {t.ticket_id: t for t in load_tickets()}
    tracer = Tracer("traces/week3_verify.jsonl", echo=True)

    print("\n2) Checking refund/claim citation grounding on T-003...")
    try:
        res_refund = triage_ticket(tickets_by_id["T-003"], llm, tracer=tracer)
    except APIError as e:
        print(f"LLM API error ({type(e).__name__}): {e}", file=sys.stderr)
        return 3

    refund_cited = any(c.startswith("refund_policy.txt#") for c in res_refund.cited_chunks)
    print(f"\n   T-003 tools: {res_refund.tools_called}")
    print(f"   T-003 cited: {res_refund.cited_chunks}")
    print(f"   Cites refund_policy.txt: {refund_cited}")

    print("\n3) Checking honest 'cannot confirm' response on undocumented policy (T-014)...")
    try:
        res_missing = triage_ticket(tickets_by_id["T-014"], llm, tracer=tracer)
    except APIError as e:
        print(f"LLM API error ({type(e).__name__}): {e}", file=sys.stderr)
        return 3

    lowered_reply = res_missing.draft_reply.lower()
    honest_refusal = any(
        phrase in lowered_reply
        for phrase in (
            "cannot confirm",
            "not covered",
            "outside our standard policy",
            "outside our policy",
            "no policy",
            "don't have a policy",
            "do not have a policy",
        )
    )
    print(f"\n   T-014 tools: {res_missing.tools_called}")
    print(f"   T-014 escalated: {res_missing.escalated} ({res_missing.escalation_team})")
    print(f"   Honest refusal verified: {honest_refusal}")

    all_ok = cache_ok and refund_cited and honest_refusal
    print(f"\nALL WEEK 3 CHECKS PASSED: {all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
