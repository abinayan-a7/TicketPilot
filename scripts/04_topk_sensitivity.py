"""Week 3 Stretch Goal: top_k sensitivity test (top_k=1 vs top_k=3) on 3 tricky multi-policy tickets.

Compares retrieved chunks (and optionally full live agent replies with --live) at top_k=1 vs top_k=3
for tickets that span multiple policy rules or documents:
  - T-003: Delivered PET moisture/torn-liner claim (spans refund window, 48h POD/2 kg sample, CoA/drying)
  - T-004: Expired October PET yellowing claim (spans 30-day expiry + PET pre-drying / yellowing guidance)
  - T-011: EU 10/2011 food-contact declaration + legal indemnification (spans legal escalation + CoA/order context)

Run:
    python scripts/04_topk_sensitivity.py                  # retrieval-only comparison
    python scripts/04_topk_sensitivity.py --live --delay 2.5 --out traces/topk_sensitivity_week3.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIError
from pydantic import BaseModel, Field

from ticketpilot.agent import load_tickets, triage_ticket
from ticketpilot.llm import LLMConfigError, OpenAICompatEmbedder, OpenAICompatLLM
from ticketpilot.rag import PolicyIndex
from ticketpilot.tools import REGISTRY, Tool
from ticketpilot.trace import Tracer

TRICKY_TICKET_IDS = ("T-003", "T-004", "T-011")


class _FixedTopKArgs(BaseModel):
    query: str = Field(
        min_length=2,
        description="Natural-language search query for Meridian Polymers policy documents and datasheets.",
    )


def _registry_with_fixed_top_k(index: PolicyIndex, fixed_k: int) -> dict[str, Tool]:
    """Return a copy of REGISTRY where search_policy_docs always retrieves exactly `fixed_k` chunks."""
    base = REGISTRY["search_policy_docs"]
    custom = dict(REGISTRY)
    custom["search_policy_docs"] = Tool(
        name=base.name,
        description=base.description,
        args_model=_FixedTopKArgs,
        func=lambda query: index.search(query=query, top_k=fixed_k),
    )
    return custom


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare top_k=1 vs top_k=3 policy retrieval on 3 tricky tickets.")
    parser.add_argument("--live", action="store_true", help="also run the full LLM triage agent at top_k=1 and top_k=3")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds to pause between live LLM runs")
    parser.add_argument("--out", default=None, help="optional path to save comparison JSON report")
    args = parser.parse_args(argv)

    load_dotenv()
    try:
        embedder = OpenAICompatEmbedder()
        llm = OpenAICompatLLM() if args.live else None
    except LLMConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 2

    index = PolicyIndex(embedder=embedder)
    try:
        stats = index.ensure_indexed()
    except APIError as e:
        print(f"Embedding API error ({type(e).__name__}): {e}", file=sys.stderr)
        return 3

    print(
        f"Policy index ready: {stats.total_chunks} chunks "
        f"(cache_hits={stats.cache_hits}, cache_misses={stats.cache_misses})"
    )

    tickets_by_id = {t.ticket_id: t for t in load_tickets()}
    report: list[dict[str, Any]] = []

    for i, tid in enumerate(TRICKY_TICKET_IDS):
        ticket = tickets_by_id[tid]
        query = f"{ticket.subject}. {ticket.body}"

        try:
            r1 = index.search(query, top_k=1)["results"]
            r3 = index.search(query, top_k=3)["results"]
        except APIError as e:
            print(f"Embedding API error ({type(e).__name__}): {e}", file=sys.stderr)
            return 3

        print(f"\n{'=' * 72}")
        print(f"[{tid}] {ticket.subject}")
        print("  Direct retrieval top_k=1:")
        for c in r1:
            print(f"    - {c['chunk_id']} ({c['score']:.4f}) :: {c['section']}")
        print("  Direct retrieval top_k=3:")
        for c in r3:
            print(f"    - {c['chunk_id']} ({c['score']:.4f}) :: {c['section']}")

        entry: dict[str, Any] = {
            "ticket_id": tid,
            "subject": ticket.subject,
            "direct_top_k_1": [{"chunk_id": c["chunk_id"], "score": c["score"], "section": c["section"]} for c in r1],
            "direct_top_k_3": [{"chunk_id": c["chunk_id"], "score": c["score"], "section": c["section"]} for c in r3],
        }

        if llm is not None:
            tracer = Tracer("traces/topk_sensitivity.jsonl", echo=False)
            for k_idx, k in enumerate((1, 3)):
                if (i > 0 or k_idx > 0) and args.delay > 0:
                    time.sleep(args.delay)
                try:
                    res = triage_ticket(ticket, llm, registry=_registry_with_fixed_top_k(index, k), tracer=tracer)
                except APIError as e:
                    print(f"LLM API error ({type(e).__name__}): {e}", file=sys.stderr)
                    return 3

                entry[f"live_top_k_{k}"] = {
                    "tools_called": res.tools_called,
                    "retrieved_chunks": [
                        {"chunk_id": c["chunk_id"], "score": c["score"]} for c in res.policy_chunks_retrieved
                    ],
                    "cited_chunks": res.cited_chunks,
                    "escalated": res.escalated,
                    "draft_reply": res.draft_reply,
                }
                print(f"\n  Live agent (top_k={k}):")
                print(f"    Retrieved: {[c['chunk_id'] for c in res.policy_chunks_retrieved]}")
                print(f"    Cited    : {res.cited_chunks}")
                print("    Reply    :")
                for line in res.draft_reply.strip().splitlines():
                    print(f"      {line}")

        report.append(entry)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved top_k sensitivity report to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
