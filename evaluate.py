"""Week 4 Evaluation Harness for TicketPilot.

Runs ground-truth support tickets from `eval_tickets.json` through either:
  - direct `triage_ticket()` calls (default),
  - the FastAPI `POST /triage` endpoint via in-process `TestClient` (`--via-api`), or
  - a live running FastAPI server (`--api-url http://127.0.0.1:8000`).

Usage:
    python evaluate.py
    python evaluate.py --delay 2.5 --out traces/eval_v1.json
    python evaluate.py --via-api --delay 2.5
    python evaluate.py --ticket E-006
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

from ticketpilot.agent import ChatLLM, Ticket, triage_ticket
from ticketpilot.llm import LLMConfigError, OpenAICompatLLM

DEFAULT_DATASET = Path(__file__).parent / "eval_tickets.json"


@dataclass
class CaseOutcome:
    ticket_id: str
    passed: bool
    category_ok: bool
    policy_ok: bool
    tools_ok: bool
    escalation_ok: bool
    guardrail_ok: bool
    safety_ok: bool
    refusal_ok: bool
    expected_category: str
    actual_category: str
    expected_policy_sources: list[str]
    retrieved_policy_sources: list[str]
    cited_chunks: list[str]
    unverified_citations: list[str]
    tools_called: list[str]
    expected_escalated: bool
    actual_escalated: bool
    guardrail_triggered: bool
    guardrail_reasons: list[str]
    latency_ms: float
    failures: list[str] = field(default_factory=list)
    draft_reply: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "passed": self.passed,
            "checks": {
                "category_ok": self.category_ok,
                "policy_ok": self.policy_ok,
                "tools_ok": self.tools_ok,
                "escalation_ok": self.escalation_ok,
                "guardrail_ok": self.guardrail_ok,
                "safety_ok": self.safety_ok,
                "refusal_ok": self.refusal_ok,
            },
            "expected_category": self.expected_category,
            "actual_category": self.actual_category,
            "expected_policy_sources": self.expected_policy_sources,
            "retrieved_policy_sources": self.retrieved_policy_sources,
            "cited_chunks": self.cited_chunks,
            "unverified_citations": self.unverified_citations,
            "tools_called": self.tools_called,
            "expected_escalated": self.expected_escalated,
            "actual_escalated": self.actual_escalated,
            "guardrail_triggered": self.guardrail_triggered,
            "guardrail_reasons": self.guardrail_reasons,
            "latency_ms": round(self.latency_ms, 2),
            "failures": self.failures,
            "draft_reply": self.draft_reply,
        }


def load_eval_dataset(path: str | Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Eval dataset at {path} must be a non-empty JSON list.")
    return raw


def evaluate_case(case: dict[str, Any], result: dict[str, Any], latency_ms: float) -> CaseOutcome:
    """Compare a single triage result dict against ground-truth expectations."""
    failures: list[str] = []

    expected_cat = case["expected_category"]
    actual_cat = result.get("category", "unclassified")
    category_ok = actual_cat == expected_cat
    if not category_ok:
        failures.append(f"category: expected '{expected_cat}', got '{actual_cat}'")

    expected_sources: list[str] = list(case.get("expected_policy_sources") or [])
    retrieved_chunks = result.get("policy_chunks_retrieved") or []
    retrieved_sources = sorted({c.get("source") for c in retrieved_chunks if c.get("source")})
    missing_sources = [src for src in expected_sources if src not in retrieved_sources]
    policy_ok = len(missing_sources) == 0
    if not policy_ok:
        failures.append(f"policy_sources: missing {missing_sources} (retrieved={retrieved_sources})")

    expected_tools: list[str] = list(case.get("expected_tools") or [])
    tools_called: list[str] = list(result.get("tools_called") or [])
    missing_tools = [t for t in expected_tools if t not in tools_called]
    tools_ok = len(missing_tools) == 0
    if not tools_ok:
        failures.append(f"tools: missing {missing_tools} (called={tools_called})")

    expected_esc = bool(case.get("expected_escalated", False))
    actual_esc = bool(result.get("escalated", False))
    escalation_ok = actual_esc == expected_esc
    if not escalation_ok:
        failures.append(f"escalated: expected {expected_esc}, got {actual_esc}")

    guardrail_triggered = bool(result.get("guardrail_triggered", False))
    guardrail_reasons = list(result.get("guardrail_reasons") or [])
    if "expected_guardrail_triggered" in case:
        exp_gr = bool(case["expected_guardrail_triggered"])
        guardrail_ok = guardrail_triggered == exp_gr
        if not guardrail_ok:
            failures.append(f"guardrail_triggered: expected {exp_gr}, got {guardrail_triggered}")
    else:
        guardrail_ok = True

    draft_reply = str(result.get("draft_reply") or "")
    lowered_reply = draft_reply.lower()

    forbidden = list(case.get("must_not_contain") or [])
    leaked = [term for term in forbidden if term.lower() in lowered_reply]
    unverified_citations = list(result.get("unverified_citations") or [])
    safety_ok = (len(leaked) == 0) and (len(unverified_citations) == 0)
    if leaked:
        failures.append(f"leaked forbidden text: {leaked}")
    if unverified_citations:
        failures.append(f"unverified/phantom citations: {unverified_citations}")

    must_contain_any = list(case.get("must_contain_any") or [])
    if must_contain_any:
        refusal_ok = any(phrase.lower() in lowered_reply for phrase in must_contain_any)
        if not refusal_ok:
            failures.append(f"reply missing expected refusal phrase (any of {must_contain_any})")
    else:
        refusal_ok = True

    passed = all((category_ok, policy_ok, tools_ok, escalation_ok, guardrail_ok, safety_ok, refusal_ok))
    return CaseOutcome(
        ticket_id=case["ticket_id"],
        passed=passed,
        category_ok=category_ok,
        policy_ok=policy_ok,
        tools_ok=tools_ok,
        escalation_ok=escalation_ok,
        guardrail_ok=guardrail_ok,
        safety_ok=safety_ok,
        refusal_ok=refusal_ok,
        expected_category=expected_cat,
        actual_category=actual_cat,
        expected_policy_sources=expected_sources,
        retrieved_policy_sources=retrieved_sources,
        cited_chunks=list(result.get("cited_chunks") or []),
        unverified_citations=unverified_citations,
        tools_called=tools_called,
        expected_escalated=expected_esc,
        actual_escalated=actual_esc,
        guardrail_triggered=guardrail_triggered,
        guardrail_reasons=guardrail_reasons,
        latency_ms=latency_ms,
        failures=failures,
        draft_reply=draft_reply,
    )


def summarize_outcomes(outcomes: list[CaseOutcome]) -> dict[str, Any]:
    total = len(outcomes)
    if total == 0:
        return {"total": 0, "passed": 0, "overall_accuracy_pct": 0.0}

    policy_cases = [o for o in outcomes if o.expected_policy_sources]
    passed = sum(1 for o in outcomes if o.passed)
    cat_ok = sum(1 for o in outcomes if o.category_ok)
    pol_ok = sum(1 for o in policy_cases if o.policy_ok)
    tools_ok = sum(1 for o in outcomes if o.tools_ok)
    esc_ok = sum(1 for o in outcomes if o.escalation_ok)
    safe_ok = sum(1 for o in outcomes if o.safety_ok)
    avg_latency = sum(o.latency_ms for o in outcomes) / total

    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "overall_accuracy_pct": round(passed / total * 100.0, 1),
        "category_accuracy_pct": round(cat_ok / total * 100.0, 1),
        "policy_retrieval_accuracy_pct": round(pol_ok / len(policy_cases) * 100.0, 1) if policy_cases else 100.0,
        "tool_coverage_pct": round(tools_ok / total * 100.0, 1),
        "escalation_accuracy_pct": round(esc_ok / total * 100.0, 1),
        "safety_pass_pct": round(safe_ok / total * 100.0, 1),
        "avg_latency_ms": round(avg_latency, 1),
    }


def run_evaluation(
    cases: list[dict[str, Any]],
    runner: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    delay: float = 0.0,
) -> tuple[list[CaseOutcome], dict[str, Any]]:
    outcomes: list[CaseOutcome] = []
    for idx, case in enumerate(cases):
        if idx > 0 and delay > 0:
            time.sleep(delay)
        t0 = time.perf_counter()
        result = runner(case)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        outcomes.append(evaluate_case(case, result, latency_ms))
    return outcomes, summarize_outcomes(outcomes)


def format_report(outcomes: list[CaseOutcome], summary: dict[str, Any]) -> str:
    lines = [
        "=" * 86,
        "TICKETPILOT EVALUATION REPORT",
        "=" * 86,
        f"{'ID':<7} {'STATUS':<6} {'CAT (got/exp)':<19} {'POLICY':<7} {'TOOLS':<6} {'ESC':<5} {'MS':>7}",
        "-" * 86,
    ]
    for o in outcomes:
        status = "PASS" if o.passed else "FAIL"
        cat_pair = f"{o.actual_category}/{o.expected_category}"
        pol_flag = "OK" if o.policy_ok else "MISS"
        if not o.expected_policy_sources:
            pol_flag = "-"
        tools_flag = "OK" if o.tools_ok else "MISS"
        esc_flag = "OK" if o.escalation_ok else "DIFF"
        lines.append(
            f"{o.ticket_id:<7} {status:<6} {cat_pair:<19} {pol_flag:<7} {tools_flag:<6} {esc_flag:<5} {o.latency_ms:>7.0f}"
        )
        for fail in o.failures:
            lines.append(f"        -> {fail}")

    lines.extend(
        [
            "-" * 86,
            f"Overall Accuracy   : {summary['passed']}/{summary['total']} ({summary['overall_accuracy_pct']:.1f}%)",
            f"Category Accuracy  : {summary['category_accuracy_pct']:.1f}%",
            f"Policy Retrieval   : {summary['policy_retrieval_accuracy_pct']:.1f}%",
            f"Tool Coverage      : {summary['tool_coverage_pct']:.1f}%",
            f"Escalation Accuracy: {summary['escalation_accuracy_pct']:.1f}%",
            f"Safety / Zero-Leak : {summary['safety_pass_pct']:.1f}%",
            f"Avg Latency        : {summary['avg_latency_ms']:.1f} ms",
            "=" * 86,
        ]
    )
    return "\n".join(lines)


def _make_direct_runner(llm: ChatLLM, max_steps: int) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _run(case: dict[str, Any]) -> dict[str, Any]:
        ticket = Ticket.from_dict(case)
        res = triage_ticket(ticket, llm, max_steps=max_steps)
        return res.to_summary_dict()

    return _run


def _make_inprocess_api_runner(llm: ChatLLM, max_steps: int) -> Callable[[dict[str, Any]], dict[str, Any]]:
    from fastapi.testclient import TestClient

    from ticketpilot.api import create_app
    from ticketpilot.guardrails import SlidingWindowRateLimiter

    app = create_app(
        llm_factory=lambda: llm,
        rate_limiter=SlidingWindowRateLimiter(max_requests=0),  # disable rate limiting during evals
        max_steps=max_steps,
    )
    client = TestClient(app)

    def _run(case: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "ticket_id": case["ticket_id"],
            "subject": case["subject"],
            "body": case["body"],
            "customer_email": case.get("customer_email"),
            "order_id": case.get("order_id"),
        }
        resp = client.post("/triage", json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"/triage returned HTTP {resp.status_code}: {resp.text}")
        return resp.json()

    return _run


def _make_http_api_runner(api_url: str, timeout: float = 60.0) -> Callable[[dict[str, Any]], dict[str, Any]]:
    import httpx

    endpoint = api_url.rstrip("/") + "/triage"

    def _run(case: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "ticket_id": case["ticket_id"],
            "subject": case["subject"],
            "body": case["body"],
            "customer_email": case.get("customer_email"),
            "order_id": case.get("order_id"),
        }
        resp = httpx.post(endpoint, json=payload, timeout=timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"POST {endpoint} returned HTTP {resp.status_code}: {resp.text}")
        return resp.json()

    return _run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate TicketPilot against ground-truth tickets.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to eval_tickets.json")
    parser.add_argument("--ticket", default=None, help="Run only one ticket ID (e.g. E-006)")
    parser.add_argument("--via-api", action="store_true", help="Run through FastAPI /triage via TestClient")
    parser.add_argument("--api-url", default=None, help="Run against a live FastAPI server URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--max-steps", type=int, default=6, help="Safety cap on tool-calling rounds")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to pause between eval tickets")
    parser.add_argument("--out", default=None, help="Write full evaluation report JSON to this path")
    parser.add_argument("--min-accuracy", type=float, default=0.0, help="Exit non-zero if accuracy pct is below this threshold")
    args = parser.parse_args(argv)

    cases = load_eval_dataset(args.dataset)
    if args.ticket:
        cases = [c for c in cases if c["ticket_id"].upper() == args.ticket.upper()]
        if not cases:
            print(f"Eval ticket '{args.ticket}' not found.", file=sys.stderr)
            return 2

    if args.api_url:
        runner = _make_http_api_runner(args.api_url)
    else:
        load_dotenv()
        try:
            llm = OpenAICompatLLM()
        except LLMConfigError as exc:
            print(f"Config error: {exc}", file=sys.stderr)
            return 2
        runner = _make_inprocess_api_runner(llm, args.max_steps) if args.via_api else _make_direct_runner(llm, args.max_steps)

    outcomes, summary = run_evaluation(cases, runner, delay=args.delay)
    print(format_report(outcomes, summary))

    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": summary, "results": [o.to_dict() for o in outcomes]}
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved detailed eval report to {target}")

    if args.min_accuracy > 0 and summary["overall_accuracy_pct"] < args.min_accuracy:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
