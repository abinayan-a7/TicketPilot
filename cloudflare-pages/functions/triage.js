import {
  UpstreamError,
  checkRateLimit,
  cleanByokHeader,
  clientKeyFromRequest,
  consumeQuota,
  createGeminiClient,
  findReplayForTicket,
  getQuotaSnapshot,
  getRuntimeConfig,
  jsonResponse,
  shortId,
  triageTicket,
  validateTriagePayload,
} from "./_lib/engine.js";

export async function handleTriagePost(request, env, llmClientOverride = null) {
  const requestId = shortId(12);
  const url = new URL(request.url);
  const mode = url.searchParams.get("mode") || "live";
  if (mode !== "live" && mode !== "replay") {
    return jsonResponse(
      {
        request_id: requestId,
        error: "validation_error",
        detail: [{ loc: ["query", "mode"], msg: "Input should be 'live' or 'replay'", type: "literal_error" }],
      },
      422
    );
  }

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

  const validated = validateTriagePayload(rawBody);
  if (!validated.ok) {
    return jsonResponse({ request_id: requestId, error: "validation_error", detail: validated.errors }, 422);
  }
  const payload = validated.value;

  if (mode === "replay") {
    const t0 = performance.now();
    const replay = findReplayForTicket(payload);
    if (!replay) {
      return jsonResponse(
        {
          request_id: requestId,
          error: "replay_not_available",
          detail:
            "Instant Demo Replay is available for the 6 curated preset tickets. For custom ticket text, use Live mode or supply your own Gemini API key.",
        },
        404
      );
    }
    const ticketId = payload.ticket_id || `REPLAY-${shortId(6).toUpperCase()}`;
    return jsonResponse({
      request_id: requestId,
      ticket_id: ticketId,
      subject: payload.subject,
      ...replay,
      latency_ms: Math.round((performance.now() - t0) * 100) / 100,
      demo_replay: true,
      auth_mode: "replay",
    });
  }

  const { key: byokKey, error: keyErr } = cleanByokHeader(request);
  if (keyErr) return keyErr;

  const cfg = getRuntimeConfig(env);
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

  if (!byokKey) {
    const q = consumeQuota(cfg.dailyLiveLimit, 1);
    if (!q.allowed) {
      return jsonResponse(
        {
          request_id: requestId,
          error: "daily_quota_exceeded",
          detail: `Shared daily live demo quota reached (${q.used}/${q.limit} requests today). Switch to Instant Demo Replay or supply your own Gemini API key in Settings.`,
          daily_quota: getQuotaSnapshot(cfg.dailyLiveLimit),
        },
        429
      );
    }
  }

  const ticket = {
    ticket_id: payload.ticket_id || `API-${shortId(8).toUpperCase()}`,
    subject: payload.subject,
    body: payload.body,
    customer_email: payload.customer_email,
    order_id: payload.order_id,
  };

  const t0 = performance.now();
  try {
    const client =
      llmClientOverride ||
      createGeminiClient({
        apiKey: byokKey || cfg.apiKey,
        baseUrl: cfg.baseUrl,
        model: cfg.model,
        embeddingModel: cfg.embeddingModel,
      });
    const res = await triageTicket(ticket, client, 6);
    const latencyMs = Math.round((performance.now() - t0) * 100) / 100;
    return jsonResponse({
      request_id: requestId,
      ...res,
      latency_ms: latencyMs,
      demo_replay: false,
      auth_mode: byokKey ? "byok" : "server",
    });
  } catch (err) {
    if (err instanceof UpstreamError) {
      return jsonResponse({ request_id: requestId, error: err.errorCode, detail: err.detail }, err.statusCode);
    }
    return jsonResponse(
      {
        request_id: requestId,
        error: "triage_failed",
        detail: "An internal error occurred while processing the ticket.",
      },
      503
    );
  }
}

export async function onRequestPost({ request, env }) {
  return handleTriagePost(request, env);
}
