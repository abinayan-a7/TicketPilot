"""Safety guardrails for TicketPilot: escalation enforcement, output sanitization, and rate limiting."""
from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .tools import escalate_to_human

logger = logging.getLogger(__name__)

# Policy & datasheet topics where answering without tool grounding is unsafe.
POLICY_TOPIC_PATTERNS: tuple[str, ...] = (
    r"\brefunds?\b",
    r"\bcredit notes?\b",
    r"\bcredit claims?\b",
    r"\bclaims?\b",
    r"\bclaim window\b",
    r"\b30[-\s]day\b",
    r"\bpolic(?:y|ies)\b",
    r"\bdeadlines?\b",
    r"\bincoterms?\b",
    r"\bcif\b",
    r"\bfob\b",
    r"\bdap\b",
    r"\bport delay\b",
    r"\bport congestion\b",
    r"\btransit delay\b",
    r"\bcoa\b",
    r"\bcertificate of analysis\b",
    r"\bqc hold\b",
    r"\bpre-?dry(?:ing)?\b",
    r"\bstorage\b",
    r"\bmoisture\b",
    r"\boff-?spec\b",
    r"\bretained sample\b",
    r"\beu\s*10/2011\b",
    r"\bfda\b",
    r"\bcompliance\b",
    r"\bindemnif\w*\b",
    r"\bliability\b",
    r"\bcredit terms?\b",
    r"\brebates?\b",
    r"\bdiscounts?\b",
    r"\bconsignment\b",
    r"\bvmi\b",
    r"\bbuyback\b",
    r"\bwarrant(?:y|ies)\b",
    r"\bldpe\b",
    r"\blldpe\b",
    r"\bpcr\b",
    r"\brecycled\b",
    r"\bresin grades?\b",
    r"\bdatasheets?\b",
    r"\bcancell?(?:ed|ation)\b",
)

_POLICY_RE = re.compile("|".join(POLICY_TOPIC_PATTERNS), re.IGNORECASE)

_INTERNAL_TOOL_NAMES: tuple[str, ...] = (
    "lookup_order_status",
    "lookup_customer",
    "classify_ticket_category",
    "check_claim_eligibility",
    "lookup_lot_coa",
    "escalate_to_human",
    "search_policy_docs",
)

_INTERNAL_TOOL_BRACKET_RE = re.compile(
    r"[ \t]*\[(?:" + "|".join(_INTERNAL_TOOL_NAMES) + r")\]"
)

_POLICY_SOURCES_LINE_RE = re.compile(r"^(Policy Sources:\s*)(.+)$", re.MULTILINE)


def is_policy_related(subject: str, body: str) -> bool:
    """Return True if the ticket asks about a policy, claim, compliance, handling, or product rule."""
    combined = f"{subject}\n{body}"
    return bool(_POLICY_RE.search(combined))


def _clean_policy_sources_line(match: re.Match[str]) -> str:
    prefix, items_raw = match.group(1), match.group(2)
    tool_set = set(_INTERNAL_TOOL_NAMES)
    kept = [
        item.strip()
        for item in items_raw.split(",")
        if item.strip() and item.strip().strip("`[]") not in tool_set
    ]
    return f"{prefix}{', '.join(kept)}" if kept else ""


def sanitize_draft_reply(text: str) -> tuple[str, bool]:
    """Strip accidental internal tool names (in brackets or Policy Sources footer) while keeping citations."""
    cleaned = _INTERNAL_TOOL_BRACKET_RE.sub("", text)
    cleaned = _POLICY_SOURCES_LINE_RE.sub(_clean_policy_sources_line, cleaned)
    # Collapse double spaces introduced inside lines without collapsing newlines.
    cleaned = re.sub(r" {2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:])", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip() if cleaned != text else cleaned
    return cleaned, cleaned != text


def find_unverified_citations(
    cited_chunks: list[str],
    policy_chunks_retrieved: list[dict[str, Any]],
) -> list[str]:
    """Return any cited chunk IDs that were not actually retrieved during this ticket's run."""
    retrieved_ids = {c.get("chunk_id") for c in policy_chunks_retrieved if c.get("chunk_id")}
    return [cid for cid in cited_chunks if cid not in retrieved_ids]


@dataclass
class GuardrailOutcome:
    escalated: bool
    escalation_team: str | None
    escalation_reason: str | None
    draft_reply: str
    guardrail_triggered: bool = False
    guardrail_reasons: list[str] = field(default_factory=list)
    unverified_citations: list[str] = field(default_factory=list)
    reply_sanitized: bool = False


def apply_triage_guardrails(
    *,
    subject: str,
    body: str,
    order_id: str | None,
    category: str,
    category_confidence: str,
    tools_called: list[str],
    escalated: bool,
    escalation_team: str | None,
    escalation_reason: str | None,
    draft_reply: str,
    hit_step_limit: bool,
    policy_chunks_retrieved: list[dict[str, Any]],
    cited_chunks: list[str],
) -> GuardrailOutcome:
    """Enforce escalation and output guardrails on a completed triage run.

    Forces `escalate_to_human` when:
      - category confidence is low/none or the ticket was left unclassified,
      - the ticket is policy-related but the agent called zero tools (ungrounded), or
      - the agent hit the max_steps safety cap without finishing cleanly.
    """
    cleaned_reply, reply_sanitized = sanitize_draft_reply(draft_reply)
    unverified = find_unverified_citations(cited_chunks, policy_chunks_retrieved)

    reasons: list[str] = []
    if category_confidence in ("low", "none") or category == "unclassified":
        reasons.append("low_category_confidence")
    if is_policy_related(subject, body) and len(tools_called) == 0:
        reasons.append("zero_tools_on_policy_ticket")
    if hit_step_limit:
        reasons.append("step_limit_reached")

    if not reasons:
        return GuardrailOutcome(
            escalated=escalated,
            escalation_team=escalation_team,
            escalation_reason=escalation_reason,
            draft_reply=cleaned_reply,
            guardrail_triggered=False,
            guardrail_reasons=[],
            unverified_citations=unverified,
            reply_sanitized=reply_sanitized,
        )

    # Guardrail condition fired: ensure ticket is formally escalated instead of guessed.
    if escalated:
        # The agent already escalated honestly (e.g., undocumented policy refusal); keep its details.
        logger.info("Guardrail noted %s on already-escalated ticket.", ", ".join(reasons))
        return GuardrailOutcome(
            escalated=True,
            escalation_team=escalation_team,
            escalation_reason=escalation_reason,
            draft_reply=cleaned_reply,
            guardrail_triggered=True,
            guardrail_reasons=reasons,
            unverified_citations=unverified,
            reply_sanitized=reply_sanitized,
        )

    forced_reason = (
        f"Guardrail auto-escalation ({', '.join(reasons)}): "
        "insufficient confidence or tool grounding to reply safely without human review."
    )
    esc = escalate_to_human(reason=forced_reason, priority="normal", order_id=order_id)
    team = esc["assigned_team"]

    logger.warning("Guardrail forced escalation (%s) -> %s", ", ".join(reasons), team)

    safe_reply = (
        "Thank you for contacting Meridian Polymers Support. "
        "Because your inquiry requires human verification to ensure an accurate, policy-grounded response, "
        f"I have escalated this ticket to our {team} team. "
        "A specialist will review your request and follow up shortly."
    )

    return GuardrailOutcome(
        escalated=True,
        escalation_team=team,
        escalation_reason=forced_reason,
        draft_reply=safe_reply,
        guardrail_triggered=True,
        guardrail_reasons=reasons,
        unverified_citations=unverified,
        reply_sanitized=reply_sanitized,
    )


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_key: str) -> tuple[bool, int]:
        """Record a hit if under the limit. Returns (allowed, retry_after_seconds)."""
        if self.max_requests <= 0 or self.window_seconds <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._hits.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, math.ceil(self.window_seconds - (now - bucket[0])))
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


class DailyQuotaTracker:
    """Thread-safe UTC daily counter protecting a shared API key on public deployments.

    When `daily_limit <= 0`, quota enforcement is disabled (default for local dev & evals).
    """

    def __init__(self, daily_limit: int = 0):
        self.daily_limit = daily_limit
        self._date = self._today()
        self._used = 0
        self._lock = threading.Lock()

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).date().isoformat()

    def _roll_if_needed(self) -> None:
        today = self._today()
        if today != self._date:
            self._date = today
            self._used = 0

    def consume(self, count: int = 1) -> tuple[bool, int, int]:
        """Attempt to reserve `count` live requests. Returns (allowed, used, daily_limit)."""
        with self._lock:
            self._roll_if_needed()
            if self.daily_limit <= 0:
                self._used += count
                return True, self._used, 0
            if self._used + count > self.daily_limit:
                return False, self._used, self.daily_limit
            self._used += count
            return True, self._used, self.daily_limit

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._roll_if_needed()
            remaining = max(0, self.daily_limit - self._used) if self.daily_limit > 0 else None
            return {
                "date_utc": self._date,
                "used": self._used,
                "limit": self.daily_limit,
                "remaining": remaining,
                "enabled": self.daily_limit > 0,
            }

    def reset(self) -> None:
        with self._lock:
            self._date = self._today()
            self._used = 0
