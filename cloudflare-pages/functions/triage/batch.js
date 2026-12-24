import {
  UpstreamError,
  checkRateLimit,
  cleanByokHeader,
  clientKeyFromRequest,
  consumeQuota,
  createGeminiClient,
  getRuntimeConfig,
  jsonResponse,
  shortId,
  triageTicket,
  validateTriagePayload,
} from "../_lib/engine.js";

export async function handleBatchPost(request, env, llmClientFactory = null) {
  const requestId = shortId(12);
  let rawBody;
  try {
    rawBody = await request.json();
  } catch {
    return jsonResponse(
      {
        request_id: requestId,
        error: "validation_error",
        detail: [{ loc: ["body"], msg: "JSON decode error", type: "json_invalid" }],
      },
      422
    );
  }

  const ticketsRaw = rawBody?.tickets;
  if (!Array.isArray(ticketsRaw) || ticketsRaw.length === 0) {
    return jsonResponse(
      {
        request_id: requestId,
        error: "validation_error",
        detail: [{ loc: ["body", "tickets"], msg: "List should have at least 1 item", type: "too_short" }],
      },
      422
    );
  }

  const cfg = getRuntimeConfig(env);
  if (ticketsRaw.length > cfg.maxBatchSize) {
    return jsonResponse(
      {
        request_id: requestId,
        error: "validation_error",
        detail: [
          {
            loc: ["body", "tickets"],
            msg: `Batch requests are capped at ${cfg.maxBatchSize} tickets on this deployment.`,
            type: "too_long",
          },
        ],
      },
      422
    );
  }

  const validatedTickets = [];
  for (let i = 0; i < ticketsRaw.length; i++) {
    const v = validateTriagePayload(ticketsRaw[i]);
    if (!v.ok) {
      return jsonResponse(
        {
          request_id: requestId,
          error: "validation_error",
          detail: v.errors.map((e) => ({ ...e, loc: ["body", "tickets", i, ...e.loc.slice(1)] })),
        },
        422
      );
    }
    validatedTickets.push(v.value);
  }

  const { key: byokKey, error: keyErr } = cleanByokHeader(request);
  if (keyErr) return keyErr;

  const rl = checkRateLimit(clientKeyFromRequest(request), cfg.rateLimitRpm);
  if (!rl.allowed) {
    return jsonResponse(
      {
        request_id: requestId,
        error: "rate_limit_exceeded",
        detail: `Rate limit exceeded. Retry after ${rl.retryAfter} seconds.`,
      },
      429,
      { "Retry-After": String(rl.retryAfter) }
    );
  }

  const batchStart = performance.now();
  const results = [];
  let succeeded = 0;
  let failed = 0;

  for (const item of validatedTickets) {
    const ticketId = item.ticket_id || `API-${shortId(8).toUpperCase()}`;
    const t0 = performance.now();

    if (!byokKey) {
      const q = consumeQuota(cfg.dailyLiveLimit, 1);
      if (!q.allowed) {
        failed++;
        results.push({
          ticket_id: ticketId,
          ok: false,
          latency_ms: 0,
          result: null,
          error: {
            error: "daily_quota_exceeded",
            detail: `Shared daily live demo quota reached (${q.used}/${q.limit} requests today).`,
          },
        });
        continue;
      }
    }

    try {
      const client = llmClientFactory
        ? llmClientFactory()
        : createGeminiClient({
            apiKey: byokKey || cfg.apiKey,
            baseUrl: cfg.baseUrl,
            model: cfg.model,
            embeddingModel: cfg.embeddingModel,
          });
      const res = await triageTicket({ ...item, ticket_id: ticketId }, client, 6);
      const latencyMs = Math.round((performance.now() - t0) * 100) / 100;
      succeeded++;
      results.push({
        ticket_id: ticketId,
        ok: true,
        latency_ms: latencyMs,
        result: {
          request_id: requestId,
          ...res,
          latency_ms: latencyMs,
          demo_replay: false,
          auth_mode: byokKey ? "byok" : "server",
        },
        error: null,
      });
    } catch (err) {
      const latencyMs = Math.round((performance.now() - t0) * 100) / 100;
      failed++;
      const error =
        err instanceof UpstreamError
          ? { error: err.errorCode, detail: err.detail }
          : { error: "triage_failed", detail: "An internal error occurred while processing the ticket." };
      results.push({
        ticket_id: ticketId,
        ok: false,
        latency_ms: latencyMs,
        result: null,
        error,
      });
    }
  }

  return jsonResponse({
    request_id: requestId,
    total_tickets: results.length,
    succeeded,
    failed,
    total_latency_ms: Math.round((performance.now() - batchStart) * 100) / 100,
    results,
  });
}

export async function onRequestPost({ request, env }) {
  return handleBatchPost(request, env);
}
