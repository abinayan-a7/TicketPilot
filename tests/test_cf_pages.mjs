import test from "node:test";
import assert from "node:assert/strict";

import worker from "../cloudflare-pages/worker.js";
import { onRequestGet as healthGet } from "../cloudflare-pages/functions/health.js";
import { onRequestGet as presetsGet } from "../cloudflare-pages/functions/api/presets.js";
import { handleTriagePost } from "../cloudflare-pages/functions/triage.js";
import { handleBatchPost } from "../cloudflare-pages/functions/triage/batch.js";
import {
  checkClaimEligibility,
  classifyTicketCategory,
  lookupLotCoa,
  lookupOrderStatus,
  resetLimitersForTest,
  sanitizeDraftReply,
} from "../cloudflare-pages/functions/_lib/engine.js";
import { DEMO_PRESETS, POLICY_CHUNKS } from "../cloudflare-pages/functions/_lib/data.js";

function makeJsonReq(url, body, headers = {}) {
  return new Request(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(body),
  });
}

function scriptedClient(replies) {
  const queue = [...replies];
  return {
    async chat() {
      return queue.shift();
    },
    async embed() {
      // Return first policy chunk's exact embedding so cosine similarity is 1.0 deterministically
      return POLICY_CHUNKS[0].embedding;
    },
  };
}

test("allowlists strip internal notes from orders and CoAs", () => {
  const order = lookupOrderStatus("so10424");
  assert.equal(order.found, true);
  assert.equal(order.order_id, "SO-10424");
  assert.equal("internal_note" in order, false);
  assert.equal(JSON.stringify(order).includes("0.52"), false);

  const coa = lookupLotCoa("l2611 0462");
  assert.equal(coa.found, true);
  assert.equal(coa.coa_status, "Pending QC release");
  assert.equal("internal_lab_note" in coa, false);
  assert.equal(JSON.stringify(coa).includes("0.52"), false);
});

test("claim eligibility and classifier match Python logic", () => {
  assert.equal(checkClaimEligibility("SO-10423").eligible, true);
  assert.equal(checkClaimEligibility("SO-10415").eligible, false);
  assert.equal(classifyTicketCategory("Following up on last Tuesday").confidence, "low");
  assert.equal(classifyTicketCategory("Vessel ETA and tracking reference for SO-10421").category, "shipping");
});

test("sanitizeDraftReply strips bracketed and Policy Sources tool names", () => {
  const raw = "Eligible [lookup_order_status] [refund_policy.txt#chunk-1].\n\nPolicy Sources: refund_policy.txt#chunk-1, check_claim_eligibility";
  const cleaned = sanitizeDraftReply(raw);
  assert.equal(cleaned.includes("lookup_order_status"), false);
  assert.equal(cleaned.includes("check_claim_eligibility"), false);
  assert.equal(cleaned.includes("[refund_policy.txt#chunk-1]"), true);
});

test("GET /health and GET /api/presets never expose LLM_API_KEY", async () => {
  resetLimitersForTest();
  const env = { LLM_API_KEY: "test-secret-never-leak", TICKETPILOT_DAILY_LIVE_LIMIT: "100", TICKETPILOT_MAX_BATCH_SIZE: "3" };

  const hResp = await healthGet({ env });
  assert.equal(hResp.status, 200);
  const hData = await hResp.json();
  assert.equal(hData.status, "ok");
  assert.equal(hData.live_configured, true);
  assert.equal(hData.daily_quota.remaining, 100);

  const pResp = await presetsGet({ env });
  const pText = await pResp.text();
  assert.equal(pResp.status, 200);
  assert.equal(pText.includes("test-secret-never-leak"), false);
  const pData = JSON.parse(pText);
  assert.equal(pData.presets.length, 6);
  assert.equal(pData.runtime.max_batch_size, 3);
});

test("POST /triage?mode=replay returns preset without touching quota", async () => {
  resetLimitersForTest();
  const env = { TICKETPILOT_DAILY_LIVE_LIMIT: "1" };
  const req = makeJsonReq("https://example.pages.dev/triage?mode=replay", DEMO_PRESETS[0].payload);
  const resp = await handleTriagePost(req, env);
  assert.equal(resp.status, 200);
  const data = await resp.json();
  assert.equal(data.demo_replay, true);
  assert.equal(data.auth_mode, "replay");
  assert.equal(data.category, "quality");
  assert.ok(data.cited_chunks.includes("refund_policy.txt#chunk-1"));

  const health = await (await healthGet({ env })).json();
  assert.equal(health.daily_quota.used, 0);
});

test("POST /triage validates empty subject/body with clean 422", async () => {
  resetLimitersForTest();
  const req = makeJsonReq("https://example.pages.dev/triage", { subject: "   ", body: "" });
  const resp = await handleTriagePost(req, {});
  assert.equal(resp.status, 422);
  const data = await resp.json();
  assert.equal(data.error, "validation_error");
  assert.equal(data.detail.length, 2);
});

test("POST /triage enforces low-confidence guardrail escalation", async () => {
  resetLimitersForTest();
  const env = { LLM_API_KEY: "test-key", TICKETPILOT_DAILY_LIVE_LIMIT: "10" };
  const client = scriptedClient([
    {
      role: "assistant",
      content: "",
      tool_calls: [{ id: "c1", type: "function", function: { name: "classify_ticket_category", arguments: '{"text":"Following up on Tuesday"}' } }],
    },
    { role: "assistant", content: "Sure, proceed as usual!" },
  ]);

  const req = makeJsonReq("https://example.pages.dev/triage", {
    subject: "Following up on Tuesday",
    body: "Are we all set with the usual arrangement?",
  });
  const resp = await handleTriagePost(req, env, client);
  assert.equal(resp.status, 200);
  const data = await resp.json();
  assert.equal(data.escalated, true);
  assert.equal(data.guardrail_triggered, true);
  assert.ok(data.guardrail_reasons.includes("low_category_confidence"));
  assert.equal(data.draft_reply.includes("proceed as usual"), false);
});

test("POST /triage enforces daily quota and allows BYOK bypass", async () => {
  resetLimitersForTest();
  const env = { LLM_API_KEY: "shared-key", TICKETPILOT_DAILY_LIVE_LIMIT: "1", TICKETPILOT_RATE_LIMIT_RPM: "30" };
  const mkClient = () =>
    scriptedClient([
      {
        role: "assistant",
        content: "",
        tool_calls: [
          { id: "c1", type: "function", function: { name: "classify_ticket_category", arguments: '{"text":"Vessel ETA SO-10421"}' } },
          { id: "c2", type: "function", function: { name: "lookup_order_status", arguments: '{"order_id":"SO-10421"}' } },
        ],
      },
      { role: "assistant", content: "Order SO-10421 is shipped via Maersk." },
    ]);

  const payload = { order_id: "SO-10421", subject: "Vessel ETA SO-10421", body: "Where is SO-10421?" };
  const r1 = await handleTriagePost(makeJsonReq("https://example.pages.dev/triage", payload), env, mkClient());
  assert.equal(r1.status, 200);

  const r2 = await handleTriagePost(makeJsonReq("https://example.pages.dev/triage", payload), env, mkClient());
  assert.equal(r2.status, 429);
  assert.equal((await r2.json()).error, "daily_quota_exceeded");

  const r3 = await handleTriagePost(
    makeJsonReq("https://example.pages.dev/triage", payload, { "X-LLM-API-Key": "byok-token-123" }),
    env,
    mkClient()
  );
  assert.equal(r3.status, 200);
  assert.equal((await r3.json()).auth_mode, "byok");
});

test("POST /triage/batch enforces max_batch_size and returns per-ticket timings", async () => {
  resetLimitersForTest();
  const env = { LLM_API_KEY: "shared-key", TICKETPILOT_MAX_BATCH_SIZE: "2", TICKETPILOT_DAILY_LIVE_LIMIT: "10" };

  // 3 tickets exceeds max_batch_size=2
  const tooMany = await handleBatchPost(
    makeJsonReq("https://example.pages.dev/triage/batch", {
      tickets: [
        { subject: "ETA 1", body: "Shipping status?" },
        { subject: "ETA 2", body: "Shipping status?" },
        { subject: "ETA 3", body: "Shipping status?" },
      ],
    }),
    env
  );
  assert.equal(tooMany.status, 422);

  // 2 tickets succeed
  const okResp = await handleBatchPost(
    makeJsonReq("https://example.pages.dev/triage/batch", {
      tickets: [
        { ticket_id: "B-1", order_id: "SO-10421", subject: "ETA SO-10421", body: "Shipping status?" },
        { ticket_id: "B-2", order_id: "SO-10421", subject: "ETA SO-10421", body: "Shipping status?" },
      ],
    }),
    env,
    () =>
      scriptedClient([
        {
          role: "assistant",
          content: "",
          tool_calls: [{ id: "c1", type: "function", function: { name: "classify_ticket_category", arguments: '{"text":"Vessel ETA SO-10421"}' } }],
        },
        { role: "assistant", content: "Shipped." },
      ])
  );
  assert.equal(okResp.status, 200);
  const data = await okResp.json();
  assert.equal(data.succeeded, 2);
  assert.equal(data.failed, 0);
  assert.ok(data.total_latency_ms >= 0);
});

test("worker.js routes API requests and falls back to env.ASSETS for UI", async () => {
  resetLimitersForTest();
  let assetFetched = null;
  const env = {
    LLM_API_KEY: "test-key",
    ASSETS: {
      async fetch(req) {
        assetFetched = new URL(req.url).pathname;
        return new Response("<html>TicketPilot</html>", { headers: { "Content-Type": "text/html" } });
      },
    },
  };

  const hResp = await worker.fetch(new Request("https://ticketpilot.workers.dev/health"), env, {});
  assert.equal(hResp.status, 200);
  assert.equal((await hResp.json()).status, "ok");

  const uiResp = await worker.fetch(new Request("https://ticketpilot.workers.dev/"), env, {});
  assert.equal(uiResp.status, 200);
  assert.equal(assetFetched, "/");
});

test("POST /triage allows greetings and grounded lookups without false guardrail escalation", async () => {
  resetLimitersForTest();
  const env = { LLM_API_KEY: "test-key", TICKETPILOT_DAILY_LIVE_LIMIT: "10" };

  // 1. Simple greeting "Hi" -> general, no escalation
  const hiClient = scriptedClient([
    { role: "assistant", content: "Hello! Welcome to Meridian Polymers Support. How can I help you today?" },
  ]);
  const hiResp = await handleTriagePost(
    makeJsonReq("https://example.pages.dev/triage", { subject: "Hi", body: "Hi" }),
    env,
    hiClient
  );
  assert.equal(hiResp.status, 200);
  const hiData = await hiResp.json();
  assert.equal(hiData.category, "general");
  assert.equal(hiData.escalated, false);
  assert.equal(hiData.guardrail_triggered, false);

  // 2. Terse order lookup "Where is SO-10421?" -> shipping, grounded, no escalation
  const orderClient = scriptedClient([
    {
      role: "assistant",
      content: "",
      tool_calls: [
        { id: "c1", type: "function", function: { name: "classify_ticket_category", arguments: '{"text":"Where is SO-10421?"}' } },
        { id: "c2", type: "function", function: { name: "lookup_order_status", arguments: '{"order_id":"SO-10421"}' } },
      ],
    },
    { role: "assistant", content: "Order SO-10421 is shipped via Maersk (MSKU4829137)." },
  ]);
  const ordResp = await handleTriagePost(
    makeJsonReq("https://example.pages.dev/triage", { subject: "Where is SO-10421?", body: "Where is SO-10421?" }),
    env,
    orderClient
  );
  assert.equal(ordResp.status, 200);
  const ordData = await ordResp.json();
  assert.equal(ordData.category, "shipping");
  assert.equal(ordData.escalated, false);
  assert.equal(ordData.guardrail_triggered, false);

  // 3. Off-topic polite refusal -> no escalation
  const offClient = scriptedClient([
    { role: "assistant", content: "I can only assist with Meridian Polymers support inquiries." },
  ]);
  const offResp = await handleTriagePost(
    makeJsonReq("https://example.pages.dev/triage", { subject: "Capital of France?", body: "What is the capital of France?" }),
    env,
    offClient
  );
  assert.equal(offResp.status, 200);
  const offData = await offResp.json();
  assert.equal(offData.escalated, false);
  assert.equal(offData.guardrail_triggered, false);
});
