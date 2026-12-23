"""Thin FastAPI service wrapping TicketPilot's `triage_ticket()` workflow and built-in Web UI.

Run locally:
    uvicorn ticketpilot.api:app --reload
"""
from __future__ import annotations

import contextlib
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import APIError, APITimeoutError, RateLimitError
from pydantic import BaseModel, Field, field_validator

from .agent import ChatLLM, Ticket, TriageResult, triage_ticket
from .demo_presets import DEMO_BATCH_PRESET, find_replay_for_ticket, list_public_presets
from .guardrails import DailyQuotaTracker, SlidingWindowRateLimiter
from .llm import LLMConfigError, OpenAICompatEmbedder, OpenAICompatLLM
from .rag import PolicyIndex
from .tools import policy_index_override
from .trace import RequestLogger

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
STATIC_DIR = Path(__file__).parent / "static"


# =============================================================================
# Request & Response Schemas
# =============================================================================
class TriageRequest(BaseModel):
    ticket_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional client-supplied ticket identifier; auto-generated if omitted.",
    )
    subject: str = Field(
        ...,
        max_length=300,
        description="Support ticket subject line (must be non-empty).",
    )
    body: str = Field(
        ...,
        max_length=8000,
        description="Support ticket body text (must be non-empty).",
    )
    customer_email: str | None = Field(
        default=None,
        max_length=254,
        description="Optional customer email address for account lookup.",
    )
    order_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional sales order ID, e.g. 'SO-10423'.",
    )

    @field_validator("subject", "body")
    @classmethod
    def _require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty or whitespace")
        return cleaned

    @field_validator("ticket_id", "order_id")
    @classmethod
    def _clean_optional_str(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("customer_email")
    @classmethod
    def _validate_optional_email(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not _EMAIL_RE.match(cleaned):
            raise ValueError("must be a valid email address")
        return cleaned


class PolicyChunkSummary(BaseModel):
    chunk_id: str
    source: str | None = None
    section: str | None = None
    score: float | None = None
    text: str | None = None


class ErrorDetail(BaseModel):
    error: str
    detail: str


class TriageResponse(BaseModel):
    request_id: str
    ticket_id: str
    subject: str
    category: str
    category_confidence: str
    tools_called: list[str]
    policy_chunks_retrieved: list[PolicyChunkSummary]
    cited_chunks: list[str]
    unverified_citations: list[str]
    escalated: bool
    escalation_team: str | None
    escalation_reason: str | None
    guardrail_triggered: bool
    guardrail_reasons: list[str]
    steps: int
    hit_step_limit: bool
    latency_ms: float
    draft_reply: str
    demo_replay: bool = False
    auth_mode: Literal["server", "byok", "replay"] = "server"


class BatchTriageRequest(BaseModel):
    tickets: list[TriageRequest] = Field(
        ...,
        min_length=1,
        max_length=25,
        description="List of tickets to triage sequentially (capped by TICKETPILOT_MAX_BATCH_SIZE).",
    )


class BatchTriageItem(BaseModel):
    ticket_id: str
    ok: bool
    latency_ms: float
    result: TriageResponse | None = None
    error: ErrorDetail | None = None


class BatchTriageResponse(BaseModel):
    request_id: str
    total_tickets: int
    succeeded: int
    failed: int
    total_latency_ms: float
    results: list[BatchTriageItem]


# =============================================================================
# Helpers
# =============================================================================
def _default_llm_factory() -> ChatLLM:
    load_dotenv()
    return OpenAICompatLLM()


def _default_byok_llm_factory(api_key: str) -> ChatLLM:
    load_dotenv()
    return OpenAICompatLLM(api_key=api_key)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        return int(raw)
    except ValueError:
        return default


def _is_live_configured() -> bool:
    load_dotenv()
    return bool(os.getenv("LLM_API_KEY") and os.getenv("LLM_BASE_URL") and os.getenv("LLM_MODEL"))


def _classify_exception(exc: Exception) -> tuple[int, str, str]:
    """Map runtime failures to safe HTTP status codes and clean error payloads (no stack traces)."""
    if isinstance(exc, LLMConfigError):
        return 503, "llm_not_configured", str(exc)
    if isinstance(exc, APITimeoutError):
        return 504, "upstream_timeout", "The LLM provider timed out while triaging this ticket."
    if isinstance(exc, RateLimitError):
        return 429, "upstream_rate_limited", "The LLM provider rate-limited this request. Please retry shortly."
    if isinstance(exc, APIError):
        return 502, "upstream_llm_error", f"Upstream LLM API error ({type(exc).__name__})."
    return 503, "triage_failed", "An internal error occurred while processing the ticket."


def _to_triage_response(
    request_id: str,
    res: TriageResult,
    latency_ms: float,
    *,
    auth_mode: Literal["server", "byok", "replay"] = "server",
    demo_replay: bool = False,
) -> TriageResponse:
    return TriageResponse(
        request_id=request_id,
        ticket_id=res.ticket_id,
        subject=res.subject,
        category=res.category,
        category_confidence=res.category_confidence,
        tools_called=res.tools_called,
        policy_chunks_retrieved=[
            PolicyChunkSummary(
                chunk_id=c["chunk_id"],
                source=c.get("source"),
                section=c.get("section"),
                score=c.get("score"),
                text=c.get("text"),
            )
            for c in res.policy_chunks_retrieved
        ],
        cited_chunks=res.cited_chunks,
        unverified_citations=res.unverified_citations,
        escalated=res.escalated,
        escalation_team=res.escalation_team,
        escalation_reason=res.escalation_reason,
        guardrail_triggered=res.guardrail_triggered,
        guardrail_reasons=res.guardrail_reasons,
        steps=res.steps,
        hit_step_limit=res.hit_step_limit,
        latency_ms=round(latency_ms, 2),
        draft_reply=res.draft_reply,
        demo_replay=demo_replay,
        auth_mode=auth_mode,
    )


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip() or "unknown"
    return request.client.host if request.client and request.client.host else "unknown"


@contextlib.contextmanager
def _byok_embedding_scope(byok_key: str | None) -> Iterator[None]:
    """Bind a request-scoped PolicyIndex when BYOK is active, sharing the disk embedding cache."""
    if not byok_key:
        yield
        return
    load_dotenv()
    try:
        embedder = OpenAICompatEmbedder(api_key=byok_key)
    except LLMConfigError:
        yield
        return
    with policy_index_override(PolicyIndex(embedder=embedder)):
        yield


# =============================================================================
# App Factory
# =============================================================================
def create_app(
    *,
    llm_factory: Callable[[], ChatLLM] | None = None,
    byok_llm_factory: Callable[[str], ChatLLM] | None = None,
    request_logger: RequestLogger | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    daily_quota: DailyQuotaTracker | None = None,
    max_steps: int = 6,
    max_batch_size: int | None = None,
) -> FastAPI:
    """Build the FastAPI app with injectable dependencies for clean offline testing."""
    app = FastAPI(
        title="TicketPilot Support Triage API",
        description=(
            "AI support ticket triage API and workbench UI for Meridian Polymers "
            "(B2B polymer resin supplier) with multi-tool lookups, policy RAG citations, "
            "safety guardrails, quota controls, and request logging."
        ),
        version="0.1.0",
    )

    make_llm = llm_factory or _default_llm_factory
    make_byok_llm = byok_llm_factory or _default_byok_llm_factory
    req_logger = request_logger or RequestLogger(os.getenv("TICKETPILOT_REQUEST_LOG", "logs/requests.jsonl"))
    limiter = rate_limiter or SlidingWindowRateLimiter(
        max_requests=_env_int("TICKETPILOT_RATE_LIMIT_RPM", 30),
        window_seconds=60.0,
    )
    quota = daily_quota or DailyQuotaTracker(daily_limit=_env_int("TICKETPILOT_DAILY_LIVE_LIMIT", 0))
    batch_cap = max(1, min(25, max_batch_size if max_batch_size is not None else _env_int("TICKETPILOT_MAX_BATCH_SIZE", 25)))

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = uuid.uuid4().hex[:12]
        details = [
            {
                "loc": list(err.get("loc", [])),
                "msg": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        req_logger.log_request(
            request_id=request_id,
            endpoint=request.url.path,
            ticket_id=None,
            status_code=422,
            latency_ms=0.0,
            error="validation_error",
        )
        return JSONResponse(
            status_code=422,
            content={"request_id": request_id, "error": "validation_error", "detail": details},
        )

    @app.get("/", include_in_schema=False)
    def index_ui() -> Any:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return JSONResponse(
                status_code=404,
                content={"error": "ui_not_found", "detail": "Static UI files are not installed."},
            )
        return FileResponse(str(index_file), media_type="text/html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "ticketpilot",
            "version": "0.1.0",
            "live_configured": _is_live_configured(),
            "daily_quota": quota.snapshot(),
        }

    @app.get("/api/presets")
    def get_presets() -> dict[str, Any]:
        load_dotenv()
        return {
            "presets": list_public_presets(),
            "batch_preset": DEMO_BATCH_PRESET,
            "runtime": {
                "live_configured": _is_live_configured(),
                "model": os.getenv("LLM_MODEL") or None,
                "rate_limit_rpm": limiter.max_requests,
                "max_batch_size": batch_cap,
                "daily_quota": quota.snapshot(),
            },
        }

    def _clean_byok_key(raw_key: str | None) -> tuple[str | None, JSONResponse | None]:
        if raw_key is None:
            return None, None
        cleaned = raw_key.strip()
        if not cleaned:
            return None, None
        if len(cleaned) > 256:
            return None, JSONResponse(
                status_code=422,
                content={
                    "error": "validation_error",
                    "detail": [{"loc": ["header", "X-LLM-API-Key"], "msg": "API key header is too long", "type": "value_error"}],
                },
            )
        return cleaned, None

    def _run_one(
        payload: TriageRequest,
        *,
        request_id: str,
        endpoint: str,
        byok_key: str | None = None,
    ) -> tuple[int, TriageResponse | None, ErrorDetail | None, float]:
        ticket_id = payload.ticket_id or f"API-{uuid.uuid4().hex[:8].upper()}"
        auth_mode: Literal["server", "byok"] = "byok" if byok_key else "server"

        if not byok_key:
            allowed_quota, used, limit = quota.consume(1)
            if not allowed_quota:
                detail = (
                    f"Shared daily live demo quota reached ({used}/{limit} requests today). "
                    "Switch to Instant Demo Replay or supply your own Gemini API key in the BYOK drawer."
                )
                req_logger.log_request(
                    request_id=request_id,
                    endpoint=endpoint,
                    ticket_id=ticket_id,
                    status_code=429,
                    latency_ms=0.0,
                    error="daily_quota_exceeded",
                )
                return 429, None, ErrorDetail(error="daily_quota_exceeded", detail=detail), 0.0

        ticket = Ticket(
            ticket_id=ticket_id,
            subject=payload.subject,
            body=payload.body,
            customer_email=payload.customer_email,
            order_id=payload.order_id,
        )
        t0 = time.perf_counter()
        try:
            llm = make_byok_llm(byok_key) if byok_key else make_llm()
            with _byok_embedding_scope(byok_key):
                res = triage_ticket(ticket, llm, max_steps=max_steps)
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            status_code, err_code, err_detail = _classify_exception(exc)
            # Never log raw exception text when BYOK is set just in case an upstream message echoes headers.
            logger.warning("TicketPilot %s failed for %s: %s (%s)", endpoint, ticket_id, err_code, type(exc).__name__)
            req_logger.log_request(
                request_id=request_id,
                endpoint=endpoint,
                ticket_id=ticket_id,
                status_code=status_code,
                latency_ms=latency_ms,
                error=f"{err_code}: {err_detail}",
            )
            return status_code, None, ErrorDetail(error=err_code, detail=err_detail), latency_ms

        latency_ms = (time.perf_counter() - t0) * 1000.0
        response_model = _to_triage_response(request_id, res, latency_ms, auth_mode=auth_mode, demo_replay=False)
        req_logger.log_request(
            request_id=request_id,
            endpoint=endpoint,
            ticket_id=res.ticket_id,
            status_code=200,
            latency_ms=latency_ms,
            category=res.category,
            category_confidence=res.category_confidence,
            tools_called=res.tools_called,
            cited_chunks=res.cited_chunks,
            escalated=res.escalated,
            guardrail_triggered=res.guardrail_triggered,
            guardrail_reasons=res.guardrail_reasons,
            error=None,
        )
        return 200, response_model, None, latency_ms

    @app.post("/triage", response_model=TriageResponse)
    def triage_endpoint(
        payload: TriageRequest,
        request: Request,
        mode: Literal["live", "replay"] = Query(default="live", description="'live' runs the agent; 'replay' returns a pre-recorded preset trace."),
        x_llm_api_key: str | None = Header(default=None, alias="X-LLM-API-Key"),
    ) -> Any:
        request_id = uuid.uuid4().hex[:12]

        if mode == "replay":
            t0 = time.perf_counter()
            replay = find_replay_for_ticket(
                ticket_id=payload.ticket_id,
                subject=payload.subject,
                body=payload.body,
            )
            if replay is None:
                req_logger.log_request(
                    request_id=request_id,
                    endpoint="/triage?mode=replay",
                    ticket_id=payload.ticket_id,
                    status_code=404,
                    latency_ms=0.0,
                    error="replay_not_available",
                )
                return JSONResponse(
                    status_code=404,
                    content={
                        "request_id": request_id,
                        "error": "replay_not_available",
                        "detail": (
                            "Instant Demo Replay is available for the 6 curated preset tickets. "
                            "For custom ticket text, use Live mode or supply your own Gemini API key."
                        ),
                    },
                )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ticket_id = payload.ticket_id or f"REPLAY-{uuid.uuid4().hex[:6].upper()}"
            resp_model = TriageResponse(
                request_id=request_id,
                ticket_id=ticket_id,
                subject=payload.subject,
                latency_ms=latency_ms,
                demo_replay=True,
                auth_mode="replay",
                **replay,
            )
            req_logger.log_request(
                request_id=request_id,
                endpoint="/triage?mode=replay",
                ticket_id=ticket_id,
                status_code=200,
                latency_ms=latency_ms,
                category=resp_model.category,
                category_confidence=resp_model.category_confidence,
                tools_called=resp_model.tools_called,
                cited_chunks=resp_model.cited_chunks,
                escalated=resp_model.escalated,
                guardrail_triggered=resp_model.guardrail_triggered,
                guardrail_reasons=resp_model.guardrail_reasons,
                error=None,
            )
            return resp_model

        byok_key, key_err = _clean_byok_key(x_llm_api_key)
        if key_err is not None:
            return key_err

        allowed, retry_after = limiter.check(_client_key(request))
        if not allowed:
            req_logger.log_request(
                request_id=request_id,
                endpoint="/triage",
                ticket_id=payload.ticket_id,
                status_code=429,
                latency_ms=0.0,
                error="rate_limit_exceeded",
            )
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={
                    "request_id": request_id,
                    "error": "rate_limit_exceeded",
                    "detail": f"Rate limit exceeded. Retry after {retry_after} seconds.",
                },
            )

        status_code, result, err, _ = _run_one(
            payload,
            request_id=request_id,
            endpoint="/triage",
            byok_key=byok_key,
        )
        if err is not None:
            content: dict[str, Any] = {"request_id": request_id, "error": err.error, "detail": err.detail}
            if err.error == "daily_quota_exceeded":
                content["daily_quota"] = quota.snapshot()
            return JSONResponse(status_code=status_code, content=content)
        assert result is not None
        return result

    @app.post("/triage/batch", response_model=BatchTriageResponse)
    def triage_batch_endpoint(
        payload: BatchTriageRequest,
        request: Request,
        x_llm_api_key: str | None = Header(default=None, alias="X-LLM-API-Key"),
    ) -> Any:
        request_id = uuid.uuid4().hex[:12]

        if len(payload.tickets) > batch_cap:
            req_logger.log_request(
                request_id=request_id,
                endpoint="/triage/batch",
                ticket_id=None,
                status_code=422,
                latency_ms=0.0,
                error="batch_limit_exceeded",
            )
            return JSONResponse(
                status_code=422,
                content={
                    "request_id": request_id,
                    "error": "validation_error",
                    "detail": [
                        {
                            "loc": ["body", "tickets"],
                            "msg": f"Batch requests are capped at {batch_cap} tickets on this deployment.",
                            "type": "too_long",
                        }
                    ],
                },
            )

        byok_key, key_err = _clean_byok_key(x_llm_api_key)
        if key_err is not None:
            return key_err

        allowed, retry_after = limiter.check(_client_key(request))
        if not allowed:
            req_logger.log_request(
                request_id=request_id,
                endpoint="/triage/batch",
                ticket_id=None,
                status_code=429,
                latency_ms=0.0,
                error="rate_limit_exceeded",
            )
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={
                    "request_id": request_id,
                    "error": "rate_limit_exceeded",
                    "detail": f"Rate limit exceeded. Retry after {retry_after} seconds.",
                },
            )

        batch_start = time.perf_counter()
        items: list[BatchTriageItem] = []
        succeeded = 0
        failed = 0

        for item_req in payload.tickets:
            status_code, result, err, latency_ms = _run_one(
                item_req,
                request_id=request_id,
                endpoint="/triage/batch",
                byok_key=byok_key,
            )
            if err is None and result is not None:
                succeeded += 1
                items.append(
                    BatchTriageItem(
                        ticket_id=result.ticket_id,
                        ok=True,
                        latency_ms=round(latency_ms, 2),
                        result=result,
                    )
                )
            else:
                failed += 1
                items.append(
                    BatchTriageItem(
                        ticket_id=item_req.ticket_id or "UNKNOWN",
                        ok=False,
                        latency_ms=round(latency_ms, 2),
                        error=err,
                    )
                )

        total_latency_ms = round((time.perf_counter() - batch_start) * 1000.0, 2)
        return BatchTriageResponse(
            request_id=request_id,
            total_tickets=len(items),
            succeeded=succeeded,
            failed=failed,
            total_latency_ms=total_latency_ms,
            results=items,
        )

    return app


app = create_app()
