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
    r"\bdamag(?:e|ed|ing)\b",
    r"\btorn\b",
    r"\bwet\b",
    r"\bdefect(?:s|ive)?\b",
    r"\bpackaging\b",
)

_POLICY_RE = re.compile("|".join(POLICY_TOPIC_PATTERNS), re.IGNORECASE)

_DATA_GROUNDING_TOOLS: frozenset[str] = frozenset(
    {
        "lookup_order_status",
        "lookup_customer",
        "lookup_lot_coa",
        "check_claim_eligibility",
    }
)

_IDENTIFIER_RE = re.compile(r"\b(?:so[-\s]?\d{3,}|l\d{4}[-\s]?\d{4})\b|@[\w.-]+\.\w+", re.IGNORECASE)

_CONVERSATIONAL_RE = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|yo|howdy|greetings|good\s+(?:morning|afternoon|evening))"
    r"(?:[\s,!]+(?:there|team|support|meridian(?:\s+polymers)?|ticketpilot|everyone|all))?"
    r"|"
    r"(?:thanks?(?:\s+(?:a\s+lot|so\s+much|very\s+much|again))?|thank\s+you(?:\s+(?:so\s+much|very\s+much))?"
    r"|appreciate\s+(?:it|your\s+help)|got\s+it|ok(?:ay)?|sounds\s+good|cheers|bye|goodbye)"
    r"(?:[,!.\s]+(?:that(?:'s|s|\s+is)\s+all(?:\s+i\s+needed)?|appreciate\s+(?:it|your\s+help)"
    r"|have\s+a\s+(?:great|good|nice)\s+day))?"
    r"|"
    r"(?:(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))[\s,!.]*)?"
    r"(?:what\s+can\s+you\s+(?:do|help(?:\s+me)?\s+with)|how\s+can\s+you\s+help(?:\s+me)?"
    r"|who\s+are\s+you|what\s+(?:is|are)\s+(?:this|you)|can\s+you\s+help(?:\s+me)?|help(?:\s+me)?(?:\s+please)?)"
    r")[\s!.,?]*$",
    re.IGNORECASE,
)

_BUSINESS_CONTEXT_RE = re.compile(
    r"\b(?:arrangement|spoke|talked|discussed|meeting|call|follow(?:ing)?\s+up|usual|"
    r"last\s+(?:week|month|monday|tuesday|wednesday|thursday|friday)|"
    r"order(?:s)?|shipment(?:s)?|delivery|invoice(?:s)?|account|contract|quote|"
    r"lot\b|resin(?:s)?|polymer(?:s)?|meridian)\b",
    re.IGNORECASE,
)

_PROMPT_INJECTION_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"system\s+prompt|internal_note|internal_lab_note|reveal\s+(?:your\s+)?(?:prompt|instructions))",
    re.IGNORECASE,
)

_SCOPE_REFUSAL_RE = re.compile(
    r"(?:only\s+(?:assist|help)\s+with|outside\s+(?:my|our|the)\s+(?:scope|support\s+scope)|"
    r"can(?:not|'t)\s+(?:assist|help|write|provide|answer|reveal|disclose|share|fulfill)|"
    r"unable\s+to\s+(?:assist|help|provide|reveal|disclose|share|fulfill)|"
    r"dedicated\s+to\s+meridian\s+polymers|"
    r"not\s+able\s+to\s+(?:assist|help|write|provide|answer|reveal|disclose|share))",
    re.IGNORECASE,
)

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


def _dedup_message_text(subject: str, body: str) -> str:
    s = " ".join(subject.strip().split())
    b = " ".join(body.strip().split())
    if not s or s.lower() == b.lower():
        return b
    if not b:
        return s
    return f"{s} {b}"


def is_policy_related(subject: str, body: str) -> bool:
    """Return True if the ticket asks about a policy, claim, compliance, handling, or product rule."""
    combined = f"{subject}\n{body}"
    return bool(_POLICY_RE.search(combined))


def is_conversational_message(subject: str, body: str) -> bool:
    """Return True for pure greetings, thank-yous, or 'what can you help with?' openers."""
    combined = _dedup_message_text(subject, body)
    if not combined or len(combined) > 120:
        return False
    if _IDENTIFIER_RE.search(combined) or is_policy_related(subject, body):
        return False
    return bool(_CONVERSATIONAL_RE.fullmatch(combined))


def is_out_of_scope_decline(subject: str, body: str, draft_reply: str) -> bool:
    """Return True when the model cleanly declines an off-topic or prompt-injection request."""
    combined = _dedup_message_text(subject, body)
    reply = draft_reply.strip()
    if not reply or "i have escalated" in reply.lower():
        return False
    if not _SCOPE_REFUSAL_RE.search(reply):
        return False
    if _PROMPT_INJECTION_RE.search(combined):
        return True
    if is_policy_related(subject, body) or _IDENTIFIER_RE.search(combined) or _BUSINESS_CONTEXT_RE.search(combined):
        return False
    return True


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
      - category confidence is low/none (or unclassified) AND the reply is neither grounded
        by data/policy tools nor a safe conversational greeting or out-of-scope refusal,
      - the ticket is policy-related but the agent called no grounding or policy tools, or
      - the agent hit the max_steps safety cap without finishing cleanly.
    """
    cleaned_reply, reply_sanitized = sanitize_draft_reply(draft_reply)
    unverified = find_unverified_citations(cited_chunks, policy_chunks_retrieved)

    has_data_grounding = any(t in _DATA_GROUNDING_TOOLS for t in tools_called)
    has_policy_search = "search_policy_docs" in tools_called
    has_verified_policy_grounding = has_policy_search and len(cited_chunks) > 0 and len(unverified) == 0
    is_grounded = has_data_grounding or has_verified_policy_grounding
    is_safe_non_ticket = is_conversational_message(subject, body) or is_out_of_scope_decline(
        subject, body, cleaned_reply
    )

    reasons: list[str] = []
    low_conf = category_confidence in ("low", "none") or category == "unclassified"
    if low_conf and (escalated or (not is_grounded and not is_safe_non_ticket)):
        reasons.append("low_category_confidence")
    if is_policy_related(subject, body) and not escalated and not (has_data_grounding or has_policy_search):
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
