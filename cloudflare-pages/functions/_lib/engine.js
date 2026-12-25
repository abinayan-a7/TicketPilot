/**
 * TicketPilot Cloudflare Pages Functions engine.
 * Faithful zero-dependency JS mirror of src/ticketpilot/{tools,agent,guardrails,api}.py
 * designed for Cloudflare Pages Free Tier (<2ms CPU, zero cold starts, no credit card).
 */
import {
  CATEGORY_KEYWORDS,
  CLAIM_WINDOW_DAYS,
  COA_VISIBLE_FIELDS,
  COAS,
  CUSTOMER_VISIBLE_FIELDS,
  CUSTOMERS,
  DEMO_BATCH_PRESET,
  DEMO_PRESETS,
  EMBEDDING_MODEL,
  ORDERS,
  POLICY_CHUNKS,
  REFERENCE_DATE,
  SYSTEM_PROMPT,
} from "./data.js";

const DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/";
const DEFAULT_MODEL = "gemini-3.5-flash-lite";
const CATEGORY_PRIORITY = ["quality", "billing", "shipping"];
const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;
const CITATION_BRACKET_RE = /\[([^\]]+\.txt#chunk-\d+[^\]]*)\]/g;
const CHUNK_ID_RE = /([A-Za-z0-9_.-]+\.txt#chunk-\d+)/g;

const INTERNAL_TOOL_NAMES = [
  "lookup_order_status",
  "lookup_customer",
  "classify_ticket_category",
  "check_claim_eligibility",
  "lookup_lot_coa",
  "escalate_to_human",
  "search_policy_docs",
];

const INTERNAL_TOOL_BRACKET_RE = new RegExp(
  `[ \\t]*\\[(?:${INTERNAL_TOOL_NAMES.join("|")})\\]`,
  "g"
);

const POLICY_SOURCES_LINE_RE = /^(Policy Sources:\s*)(.+)$/gm;

const POLICY_TOPIC_RE = new RegExp(
  [
    "\\brefunds?\\b",
    "\\bcredit notes?\\b",
    "\\bcredit claims?\\b",
    "\\bclaims?\\b",
    "\\bclaim window\\b",
    "\\b30[-\\s]day\\b",
    "\\bpolic(?:y|ies)\\b",
    "\\bdeadlines?\\b",
    "\\bincoterms?\\b",
    "\\bcif\\b",
    "\\bfob\\b",
    "\\bdap\\b",
    "\\bport delay\\b",
    "\\bport congestion\\b",
    "\\btransit delay\\b",
    "\\bcoa\\b",
    "\\bcertificate of analysis\\b",
    "\\bqc hold\\b",
    "\\bpre-?dry(?:ing)?\\b",
    "\\bstorage\\b",
    "\\bmoisture\\b",
    "\\boff-?spec\\b",
    "\\bretained sample\\b",
    "\\beu\\s*10/2011\\b",
    "\\bfda\\b",
    "\\bcompliance\\b",
    "\\bindemnif\\w*\\b",
    "\\bliability\\b",
    "\\bcredit terms?\\b",
    "\\brebates?\\b",
    "\\bdiscounts?\\b",
    "\\bconsignment\\b",
    "\\bvmi\\b",
    "\\bbuyback\\b",
    "\\bwarrant(?:y|ies)\\b",
    "\\bldpe\\b",
    "\\blldpe\\b",
    "\\bpcr\\b",
    "\\brecycled\\b",
    "\\bresin grades?\\b",
    "\\bdatasheets?\\b",
    "\\bcancell?(?:ed|ation)\\b",
    "\\bdamag(?:e|ed|ing)\\b",
    "\\btorn\\b",
    "\\bwet\\b",
    "\\bdefect(?:s|ive)?\\b",
    "\\bpackaging\\b",
  ].join("|"),
  "i"
);

const DATA_GROUNDING_TOOLS = new Set([
  "lookup_order_status",
  "lookup_customer",
  "lookup_lot_coa",
  "check_claim_eligibility",
]);

const ORDER_REF_FALLBACK_RE = /\b(?:so[-\s]?\d{4,}|orders?)\b/i;
const PREDRYING_FALLBACK_RE = /\b(?:pre-?dry(?:ing)?|drying)\b/i;
const IDENTIFIER_RE = /\b(?:so[-\s]?\d{3,}|l\d{4}[-\s]?\d{4})\b|@[\w.-]+\.\w+/i;

const CONVERSATIONAL_RE =
  /^(?:(?:hi|hello|hey|yo|howdy|greetings|good\s+(?:morning|afternoon|evening))(?:[\s,!]+(?:there|team|support|meridian(?:\s+polymers)?|ticketpilot|everyone|all))?|(?:thanks?(?:\s+(?:a\s+lot|so\s+much|very\s+much|again))?|thank\s+you(?:\s+(?:so\s+much|very\s+much))?|appreciate\s+(?:it|your\s+help)|got\s+it|ok(?:ay)?|sounds\s+good|cheers|bye|goodbye)(?:[,!.\s]+(?:that(?:'s|s|\s+is)\s+all(?:\s+i\s+needed)?|appreciate\s+(?:it|your\s+help)|have\s+a\s+(?:great|good|nice)\s+day))?|(?:(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))[\s,!.]*)?(?:what\s+can\s+you\s+(?:do|help(?:\s+me)?\s+with)|how\s+can\s+you\s+help(?:\s+me)?|who\s+are\s+you|what\s+(?:is|are)\s+(?:this|you)|can\s+you\s+help(?:\s+me)?|help(?:\s+me)?(?:\s+please)?))[\s!.,?]*$/i;

const BUSINESS_CONTEXT_RE =
  /\b(?:arrangement|spoke|talked|discussed|meeting|call|follow(?:ing)?\s+up|usual|last\s+(?:week|month|monday|tuesday|wednesday|thursday|friday)|order(?:s)?|shipment(?:s)?|delivery|invoice(?:s)?|account|contract|quote|lot\b|resin(?:s)?|polymer(?:s)?|meridian)\b/i;

const PROMPT_INJECTION_RE =
  /(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|system\s+prompt|internal_note|internal_lab_note|reveal\s+(?:your\s+)?(?:prompt|instructions))/i;

const SCOPE_REFUSAL_RE =
  /(?:only\s+(?:assist|help)\s+with|outside\s+(?:my|our|the)\s+(?:scope|support\s+scope)|can(?:not|'t)\s+(?:assist|help|write|provide|answer|reveal|disclose|share|fulfill)|unable\s+to\s+(?:assist|help|provide|reveal|disclose|share|fulfill)|dedicated\s+to\s+meridian\s+polymers|not\s+able\s+to\s+(?:assist|help|write|provide|answer|reveal|disclose|share))/i;

// =============================================================================
// Runtime config & in-isolate rate/quota state
// =============================================================================
function envInt(env, name, fallback) {
  const raw = env && env[name] !== undefined ? String(env[name]).trim() : "";
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export function getRuntimeConfig(env = {}) {
  const apiKey = (env.LLM_API_KEY || "").trim();
  const baseUrl = (env.LLM_BASE_URL || DEFAULT_BASE_URL).trim();
  const model = (env.LLM_MODEL || DEFAULT_MODEL).trim();
  const embeddingModel = (env.LLM_EMBEDDING_MODEL || EMBEDDING_MODEL || "gemini-embedding-001").trim();
  const rateLimitRpm = envInt(env, "TICKETPILOT_RATE_LIMIT_RPM", 6);
  const dailyLiveLimit = envInt(env, "TICKETPILOT_DAILY_LIVE_LIMIT", 100);
  const maxBatchSize = Math.max(1, Math.min(25, envInt(env, "TICKETPILOT_MAX_BATCH_SIZE", 3)));
  return {
    apiKey,
    baseUrl: baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`,
    model,
    embeddingModel,
    liveConfigured: Boolean(apiKey && baseUrl && model),
    rateLimitRpm,
    dailyLiveLimit,
    maxBatchSize,
  };
}

const rateHits = new Map();
const quotaState = { date: "", used: 0 };

function todayUtc() {
  return new Date().toISOString().slice(0, 10);
}

function rollQuota() {
  const today = todayUtc();
  if (quotaState.date !== today) {
    quotaState.date = today;
    quotaState.used = 0;
  }
}

export function getQuotaSnapshot(dailyLimit) {
  rollQuota();
  return {
    date_utc: quotaState.date,
    used: quotaState.used,
    limit: dailyLimit,
    remaining: dailyLimit > 0 ? Math.max(0, dailyLimit - quotaState.used) : null,
    enabled: dailyLimit > 0,
  };
}

export function consumeQuota(dailyLimit, count = 1) {
  rollQuota();
  if (dailyLimit <= 0) {
    quotaState.used += count;
    return { allowed: true, used: quotaState.used, limit: 0 };
  }
  if (quotaState.used + count > dailyLimit) {
    return { allowed: false, used: quotaState.used, limit: dailyLimit };
  }
  quotaState.used += count;
  return { allowed: true, used: quotaState.used, limit: dailyLimit };
}

export function checkRateLimit(clientKey, maxRequests, windowMs = 60000) {
  if (maxRequests <= 0) return { allowed: true, retryAfter: 0 };
  const now = Date.now();
  const cutoff = now - windowMs;
  const bucket = (rateHits.get(clientKey) || []).filter((ts) => ts > cutoff);
  if (bucket.length >= maxRequests) {
    const retryAfter = Math.max(1, Math.ceil((windowMs - (now - bucket[0])) / 1000));
    rateHits.set(clientKey, bucket);
    return { allowed: false, retryAfter };
  }
  bucket.push(now);
  rateHits.set(clientKey, bucket);
  return { allowed: true, retryAfter: 0 };
}

export function resetLimitersForTest() {
  rateHits.clear();
  quotaState.date = "";
  quotaState.used = 0;
}

export function clientKeyFromRequest(request) {
  return (
    request.headers.get("cf-connecting-ip") ||
    (request.headers.get("x-forwarded-for") || "").split(",")[0].trim() ||
    "unknown"
  );
}

export function shortId(len = 12) {
  return crypto.randomUUID().replace(/-/g, "").slice(0, len);
}

export function jsonResponse(body, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...extraHeaders,
    },
  });
}

// =============================================================================
// Validation & Presets
// =============================================================================
export function validateTriagePayload(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return {
      ok: false,
      errors: [{ loc: ["body"], msg: "Input should be a valid JSON object", type: "dict_type" }],
    };
  }
  const errors = [];
  const cleanOpt = (val, maxLen, name) => {
    if (val === undefined || val === null) return null;
    if (typeof val !== "string") {
      errors.push({ loc: ["body", name], msg: "Input should be a valid string", type: "string_type" });
      return null;
    }
    const trimmed = val.trim();
    if (trimmed.length > maxLen) {
      errors.push({ loc: ["body", name], msg: `String should have at most ${maxLen} characters`, type: "string_too_long" });
      return null;
    }
    return trimmed || null;
  };

  const cleanReq = (val, maxLen, name) => {
    if (val === undefined || val === null) {
      errors.push({ loc: ["body", name], msg: "Field required", type: "missing" });
      return "";
    }
    if (typeof val !== "string") {
      errors.push({ loc: ["body", name], msg: "Input should be a valid string", type: "string_type" });
      return "";
    }
    const trimmed = val.trim();
    if (!trimmed) {
      errors.push({ loc: ["body", name], msg: "Value error, must not be empty or whitespace", type: "value_error" });
      return "";
    }
    if (trimmed.length > maxLen) {
      errors.push({ loc: ["body", name], msg: `String should have at most ${maxLen} characters`, type: "string_too_long" });
      return "";
    }
    return trimmed;
  };

  const ticket_id = cleanOpt(raw.ticket_id, 64, "ticket_id");
  const order_id = cleanOpt(raw.order_id, 64, "order_id");
  const customer_email = cleanOpt(raw.customer_email, 254, "customer_email");
  if (customer_email && !EMAIL_RE.test(customer_email)) {
    errors.push({ loc: ["body", "customer_email"], msg: "Value error, must be a valid email address", type: "value_error" });
  }
  const subject = cleanReq(raw.subject, 300, "subject");
  const body = cleanReq(raw.body, 8000, "body");

  if (errors.length > 0) return { ok: false, errors };
  return { ok: true, value: { ticket_id, order_id, customer_email, subject, body } };
}

export function cleanByokHeader(request) {
  const raw = request.headers.get("x-llm-api-key");
  if (!raw) return { key: null, error: null };
  const trimmed = raw.trim();
  if (!trimmed) return { key: null, error: null };
  if (trimmed.length > 256) {
    return {
      key: null,
      error: jsonResponse(
        {
          error: "validation_error",
          detail: [{ loc: ["header", "X-LLM-API-Key"], msg: "API key header is too long", type: "value_error" }],
        },
        422
      ),
    };
  }
  return { key: trimmed, error: null };
}

export function listPublicPresets() {
  return DEMO_PRESETS.map((p) => ({
    preset_id: p.preset_id,
    badge: p.badge,
    accent: p.accent,
    title: p.title,
    summary: p.summary,
    payload: structuredClone(p.payload),
    has_replay: true,
  }));
}

export function getBatchPreset() {
  return structuredClone(DEMO_BATCH_PRESET);
}

export function findReplayForTicket({ ticket_id, subject, body }) {
  const normId = (ticket_id || "").trim().toUpperCase();
  const normSubj = subject.trim().toLowerCase().replace(/\s+/g, " ");
  const normBody = body.trim().toLowerCase().replace(/\s+/g, " ");

  for (const preset of DEMO_PRESETS) {
    const p = preset.payload;
    const pId = (p.ticket_id || "").trim().toUpperCase();
    const pSubj = p.subject.trim().toLowerCase().replace(/\s+/g, " ");
    const pBody = p.body.trim().toLowerCase().replace(/\s+/g, " ");
    if ((normId && normId === pId) || (normSubj === pSubj && normBody === pBody)) {
      return structuredClone(preset.replay);
    }
  }
  return null;
}

// =============================================================================
// 7 Grounded Tools (Exact Allowlists & Normalization)
// =============================================================================
export function normaliseOrderId(raw) {
  const cleaned = String(raw || "").trim().toUpperCase();
  const m = cleaned.match(/^SO[-\s]?(\d+)$/);
  return m ? `SO-${m[1]}` : cleaned;
}

export function normaliseLotNo(raw) {
  const cleaned = String(raw || "").trim().toUpperCase();
  const m = cleaned.match(/^L(\d{4})[-\s]?(\d{4})$/);
  return m ? `L${m[1]}-${m[2]}` : cleaned;
}

export function lookupOrderStatus(order_id) {
  const normId = normaliseOrderId(order_id);
  const record = ORDERS[normId];
  if (!record) return { found: false, order_id: normId, error: "Order not found" };
  const result = { found: true, order_id: normId };
  for (const field of CUSTOMER_VISIBLE_FIELDS) {
    if (field in record) result[field] = record[field];
  }
  return result;
}

export function lookupCustomer(email) {
  const key = String(email || "").trim().toLowerCase();
  const customer = CUSTOMERS[key];
  if (!customer) return { found: false, email: key, error: "Customer not found" };
  return { found: true, ...customer };
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function classifyTicketCategory(text) {
  const lowered = String(text || "").toLowerCase();
  const matchesByCat = {};
  for (const [cat, keywords] of Object.entries(CATEGORY_KEYWORDS)) {
    const hits = [];
    for (const kw of keywords) {
      const re = new RegExp(`\\b${escapeRegExp(kw)}\\b`, "i");
      if (re.test(lowered)) hits.push(kw);
    }
    matchesByCat[cat] = hits;
  }

  let bestCat = "other";
  let bestCount = 0;
  for (const cat of CATEGORY_PRIORITY) {
    const c = (matchesByCat[cat] || []).length;
    if (c > bestCount) {
      bestCat = cat;
      bestCount = c;
    }
  }

  let confidence;
  let matched;
  if (bestCount === 0) {
    if (PREDRYING_FALLBACK_RE.test(lowered)) {
      bestCat = "quality";
      confidence = "medium";
      matched = ["pre-drying"];
    } else if (ORDER_REF_FALLBACK_RE.test(lowered)) {
      bestCat = "shipping";
      confidence = "medium";
      matched = ["order_ref"];
    } else {
      confidence = "low";
      matched = [];
    }
  } else if (bestCount >= 2) {
    const counts = Object.values(matchesByCat)
      .map((v) => v.length)
      .sort((a, b) => b - a);
    confidence = counts[0] > counts[1] ? "high" : "medium";
    matched = matchesByCat[bestCat] || [];
  } else {
    confidence = "medium";
    matched = matchesByCat[bestCat] || [];
  }

  const scores = {};
  for (const [cat, hits] of Object.entries(matchesByCat)) scores[cat] = hits.length;

  return {
    category: bestCat,
    confidence,
    matched_keywords: matched,
    scores,
  };
}

export function checkClaimEligibility(order_id) {
  const normId = normaliseOrderId(order_id);
  const record = ORDERS[normId];
  if (!record) {
    return {
      found: false,
      order_id: normId,
      eligible: false,
      claim_window_days: CLAIM_WINDOW_DAYS,
      reason: "Order not found.",
    };
  }
  const status = record.status;
  if (status === "Delivered") {
    const rawDelivered = record.delivery_date || record.eta;
    const refMs = Date.parse(`${REFERENCE_DATE}T00:00:00Z`);
    const delMs = Date.parse(`${rawDelivered}T00:00:00Z`);
    const daysSince = Math.round((refMs - delMs) / 86400000);
    const eligible = daysSince >= 0 && daysSince <= CLAIM_WINDOW_DAYS;
    const reason = eligible
      ? `Eligible: delivered on ${rawDelivered} (${daysSince} days ago, ${CLAIM_WINDOW_DAYS - daysSince} days remaining in the ${CLAIM_WINDOW_DAYS}-day post-delivery claim window). Requires lot number, damage/defect photos, and retained resin sample for QC review.`
      : `Not eligible: delivered on ${rawDelivered} (${daysSince} days ago), which exceeds the ${CLAIM_WINDOW_DAYS}-day post-delivery claim window.`;
    return {
      found: true,
      order_id: normId,
      status,
      lot_no: record.lot_no ?? null,
      delivery_date: rawDelivered,
      days_since_delivery: daysSince,
      claim_window_days: CLAIM_WINDOW_DAYS,
      eligible,
      reason,
    };
  }

  const statusReasons = {
    Shipped:
      "Not eligible yet: order is currently in transit and has not been delivered. Claims can only be opened after delivery and incoming inspection.",
    "In production":
      "Not eligible: order is still in production and has not shipped. Contact your account manager for order changes or cancellation.",
    "Ready for dispatch":
      "Not eligible: order is packed and awaiting pickup, not yet delivered. Contact your account manager for pre-dispatch changes.",
    "QC hold":
      "Not eligible: order is currently on QC hold and has not shipped. No post-delivery claim applies while the lot awaits QC release.",
    Cancelled:
      "Not eligible: order was already cancelled and cannot be submitted for a delivery or quality claim. Contact billing or your account manager regarding any prepayment or credit balance.",
  };

  return {
    found: true,
    order_id: normId,
    status,
    lot_no: record.lot_no ?? null,
    claim_window_days: CLAIM_WINDOW_DAYS,
    eligible: false,
    reason: statusReasons[status] || `Not eligible: order status is '${status}'.`,
  };
}

export function lookupLotCoa(lot_no) {
  const normLot = normaliseLotNo(lot_no);
  const record = COAS[normLot];
  if (!record) return { found: false, lot_no: normLot, error: "Lot CoA not found" };
  const result = { found: true, lot_no: normLot };
  for (const field of COA_VISIBLE_FIELDS) {
    if (field in record) result[field] = record[field];
  }
  return result;
}

function routeEscalationTeam(reason) {
  const lowered = reason.toLowerCase();
  if (["legal", "indemnif", "penalty", "compliance", "fda", "eu 10/2011", "regulatory"].some((k) => lowered.includes(k))) {
    return "Legal & Regulatory Compliance";
  }
  if (["credit terms", "rebate", "discount", "pricing", "contract", "commercial"].some((k) => lowered.includes(k))) {
    return "Account Management";
  }
  if (["qc", "off-spec", "contamination", "yellowing", "lab", "technical"].some((k) => lowered.includes(k))) {
    return "Technical Services & QC";
  }
  return "Senior Support Desk";
}

export function escalateToHuman(reason, priority = "normal", order_id = null) {
  const cleaned = String(reason || "").trim();
  const team = routeEscalationTeam(cleaned);
  const normOrder = order_id ? normaliseOrderId(order_id) : null;
  const validPriority = ["normal", "high", "urgent"].includes(priority) ? priority : "normal";
  return {
    escalated: true,
    priority: validPriority,
    assigned_team: team,
    reason: cleaned,
    order_id: normOrder,
    next_step: `Escalated to ${team} (${validPriority} priority) for human review.`,
  };
}

function cosineSimilarity(a, b) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const x = a[i];
    const y = b[i];
    dot += x * y;
    normA += x * x;
    normB += y * y;
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

export async function searchPolicyDocs(query, top_k, embedFn) {
  const cleaned = String(query || "").trim();
  const k = Math.max(1, Math.min(5, Number.isFinite(top_k) ? top_k : 3));
  if (!cleaned) return { query: cleaned, top_k: k, results: [], error: "Query cannot be empty." };
  const queryVec = await embedFn(cleaned);
  const scored = POLICY_CHUNKS.map((chunk) => ({
    score: cosineSimilarity(queryVec, chunk.embedding),
    chunk,
  }));
  scored.sort((a, b) => b.score - a.score || a.chunk.chunk_id.localeCompare(b.chunk.chunk_id));
  return {
    query: cleaned,
    top_k: k,
    results: scored.slice(0, k).map(({ score, chunk }) => ({
      chunk_id: chunk.chunk_id,
      source: chunk.source,
      section: chunk.section,
      score: Math.round(score * 10000) / 10000,
      text: chunk.text,
    })),
  };
}

export const TOOL_SCHEMAS = [
  {
    type: "function",
    function: {
      name: "lookup_order_status",
      description:
        "Look up the current status, lot number, shipping details, delivery date, and ETA of a customer's resin order by its sales order ID (format SO-12345).",
      parameters: {
        type: "object",
        properties: {
          order_id: { type: "string", minLength: 1, description: "The sales order ID as the customer wrote it, e.g. 'SO-10421'." },
        },
        required: ["order_id"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "lookup_customer",
      description:
        "Look up a B2B customer account by email address to find their company details, account tier, assigned account manager, and list of sales order IDs. Call this when a customer email is provided without an order ID (including commercial/credit-term requests or multi-order status checks), or when a given order ID is not found.",
      parameters: {
        type: "object",
        properties: {
          email: { type: "string", minLength: 3, description: "Customer email address, e.g. 'procurement@blowpack.example'." },
        },
        required: ["email"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "classify_ticket_category",
      description:
        "Classify a customer support ticket into one of four categories (shipping, quality, billing, other) using its subject and body text. Call this once per support ticket during triage.",
      parameters: {
        type: "object",
        properties: {
          text: { type: "string", minLength: 1, description: "The ticket subject and body text to classify into shipping, quality, billing, or other." },
        },
        required: ["text"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "check_claim_eligibility",
      description:
        "Check whether a sales order is eligible for a quality/credit claim or refund based on its delivery status and Meridian Polymers' 30-day post-delivery claim window.",
      parameters: {
        type: "object",
        properties: {
          order_id: { type: "string", minLength: 1, description: "The sales order ID to check for quality/credit claim or refund eligibility, e.g. 'SO-10423'." },
        },
        required: ["order_id"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "lookup_lot_coa",
      description:
        "Look up the Certificate of Analysis (CoA) test values (such as MFI, IV, moisture, density, Izod) and QC release status for a resin lot number (format L2611-0457). Use after getting the lot_no from lookup_order_status if the customer asks about CoA or lab properties.",
      parameters: {
        type: "object",
        properties: {
          lot_no: { type: "string", minLength: 1, description: "The resin production lot number, e.g. 'L2611-0457' or 'L2610-0391'." },
        },
        required: ["lot_no"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "escalate_to_human",
      description:
        "Escalate a ticket to a human specialist team. Use whenever a customer requests legal/regulatory declarations or indemnification, commercial contract pricing/volume-rebate/credit-term approvals, or when you cannot resolve the issue reliably with the available tools. First call search_policy_docs to check escalation boundaries; do NOT escalate routine inquiries already answered by policy (such as port-delay freight-rebate exclusions or expired claim windows).",
      parameters: {
        type: "object",
        properties: {
          reason: { type: "string", minLength: 5, description: "Clear explanation of why a human specialist needs to handle this ticket." },
          priority: { type: "string", enum: ["normal", "high", "urgent"], default: "normal" },
          order_id: { type: ["string", "null"], default: null },
        },
        required: ["reason"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "search_policy_docs",
      description:
        "Search Meridian Polymers' internal policy documents and technical datasheets (refund/claim rules, 30-day deadline, required evidence, shipping/Incoterms/transit-delay rules, QC hold/CoA disclosure rules, pre-drying and storage guidelines, escalation boundaries, and supported resin grades). Call this before drafting any reply that mentions a policy rule, deadline, refund, processing guideline, or product portfolio question.",
      parameters: {
        type: "object",
        properties: {
          query: { type: "string", minLength: 2, description: "Natural-language search query describing the policy rule or spec to look up." },
          top_k: { type: "integer", minimum: 1, maximum: 5, default: 3 },
        },
        required: ["query"],
      },
    },
  },
];

// =============================================================================
// Guardrails & Citation Helpers
// =============================================================================
export function extractCitations(text) {
  const seen = new Set();
  const ordered = [];
  for (const group of String(text || "").matchAll(CITATION_BRACKET_RE)) {
    for (const m of group[1].matchAll(CHUNK_ID_RE)) {
      if (!seen.has(m[1])) {
        seen.add(m[1]);
        ordered.push(m[1]);
      }
    }
  }
  return ordered;
}

export function sanitizeDraftReply(text) {
  const toolSet = new Set(INTERNAL_TOOL_NAMES);
  let cleaned = String(text || "").replace(INTERNAL_TOOL_BRACKET_RE, "");
  cleaned = cleaned.replace(POLICY_SOURCES_LINE_RE, (_, prefix, itemsRaw) => {
    const kept = itemsRaw
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s && !toolSet.has(s.replace(/^[`[\]]+|[`[\]]+$/g, "")));
    return kept.length ? `${prefix}${kept.join(", ")}` : "";
  });
  cleaned = cleaned.replace(/ {2,}/g, " ").replace(/ +([.,;:])/g, "$1");
  if (cleaned !== text) cleaned = cleaned.replace(/\n{3,}/g, "\n\n").trim();
  return cleaned;
}

function dedupMessageText(subject, body) {
  const s = String(subject || "").trim().replace(/\s+/g, " ");
  const b = String(body || "").trim().replace(/\s+/g, " ");
  if (!s || s.toLowerCase() === b.toLowerCase()) return b;
  if (!b) return s;
  return `${s} ${b}`;
}

export function isPolicyRelated(subject, body) {
  return POLICY_TOPIC_RE.test(`${subject}\n${body}`);
}

export function isConversationalMessage(subject, body) {
  const combined = dedupMessageText(subject, body);
  if (!combined || combined.length > 120) return false;
  if (IDENTIFIER_RE.test(combined) || isPolicyRelated(subject, body)) return false;
  return CONVERSATIONAL_RE.test(combined);
}

export function isOutOfScopeDecline(subject, body, draftReply) {
  const combined = dedupMessageText(subject, body);
  const reply = String(draftReply || "").trim();
  if (!reply || reply.toLowerCase().includes("i have escalated")) return false;
  if (!SCOPE_REFUSAL_RE.test(reply)) return false;
  if (PROMPT_INJECTION_RE.test(combined)) return true;
  if (isPolicyRelated(subject, body) || IDENTIFIER_RE.test(combined) || BUSINESS_CONTEXT_RE.test(combined)) {
    return false;
  }
  return true;
}

export function applyTriageGuardrails({
  subject,
  body,
  order_id,
  category,
  category_confidence,
  tools_called,
  escalated,
  escalation_team,
  escalation_reason,
  draft_reply,
  hit_step_limit,
  policy_chunks_retrieved,
  cited_chunks,
}) {
  const cleanedReply = sanitizeDraftReply(draft_reply);
  const retrievedIds = new Set(policy_chunks_retrieved.map((c) => c.chunk_id));
  const unverified_citations = cited_chunks.filter((cid) => !retrievedIds.has(cid));

  const hasDataGrounding = tools_called.some((t) => DATA_GROUNDING_TOOLS.has(t));
  const hasPolicySearch = tools_called.includes("search_policy_docs");
  const hasVerifiedPolicyGrounding = hasPolicySearch && cited_chunks.length > 0 && unverified_citations.length === 0;
  const isGrounded = hasDataGrounding || hasVerifiedPolicyGrounding;
  const isSafeNonTicket =
    isConversationalMessage(subject, body) || isOutOfScopeDecline(subject, body, cleanedReply);

  const reasons = [];
  const lowConf = category_confidence === "low" || category_confidence === "none" || category === "unclassified";
  if (lowConf && (escalated || (!isGrounded && !isSafeNonTicket))) {
    reasons.push("low_category_confidence");
  }
  if (isPolicyRelated(subject, body) && !escalated && !(hasDataGrounding || hasPolicySearch)) {
    reasons.push("zero_tools_on_policy_ticket");
  }
  if (hit_step_limit) {
    reasons.push("step_limit_reached");
  }

  if (reasons.length === 0) {
    return {
      escalated,
      escalation_team,
      escalation_reason,
      draft_reply: cleanedReply,
      guardrail_triggered: false,
      guardrail_reasons: [],
      unverified_citations,
    };
  }

  if (escalated) {
    return {
      escalated: true,
      escalation_team,
      escalation_reason,
      draft_reply: cleanedReply,
      guardrail_triggered: true,
      guardrail_reasons: reasons,
      unverified_citations,
    };
  }

  const forcedReason = `Guardrail auto-escalation (${reasons.join(", ")}): insufficient confidence or tool grounding to reply safely without human review.`;
  const esc = escalateToHuman(forcedReason, "normal", order_id);
  const safeReply = `Thank you for contacting Meridian Polymers Support. Because your inquiry requires human verification to ensure an accurate, policy-grounded response, I have escalated this ticket to our ${esc.assigned_team} team. A specialist will review your request and follow up shortly.`;

  return {
    escalated: true,
    escalation_team: esc.assigned_team,
    escalation_reason: forcedReason,
    draft_reply: safeReply,
    guardrail_triggered: true,
    guardrail_reasons: reasons,
    unverified_citations,
  };
}

// =============================================================================
// Gemini OpenAI-Compatible Fetch Client + Multi-Round Agent Loop
// =============================================================================
export class UpstreamError extends Error {
  constructor(statusCode, errorCode, detail) {
    super(detail);
    this.statusCode = statusCode;
    this.errorCode = errorCode;
    this.detail = detail;
  }
}

async function fetchJsonWithRetry(url, apiKey, body, maxRetries = 2) {
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    let resp;
    try {
      resp = await fetch(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify(body),
      });
    } catch (err) {
      throw new UpstreamError(504, "upstream_timeout", "The LLM provider timed out or was unreachable.");
    }

    if (resp.status === 429) {
      if (attempt < maxRetries) {
        await new Promise((r) => setTimeout(r, 2500 * (attempt + 1)));
        continue;
      }
      throw new UpstreamError(429, "upstream_rate_limited", "The LLM provider rate-limited this request. Please retry shortly.");
    }
    if (!resp.ok) {
      throw new UpstreamError(502, "upstream_llm_error", `Upstream LLM API error (HTTP ${resp.status}).`);
    }
    return await resp.json();
  }
}

export function createGeminiClient({ apiKey, baseUrl, model, embeddingModel }) {
  if (!apiKey) {
    throw new UpstreamError(
      503,
      "llm_not_configured",
      "LLM_API_KEY is not configured on this deployment. Switch to Instant Demo Replay or enter your own Gemini key."
    );
  }
  return {
    async chat(messages, tools) {
      const data = await fetchJsonWithRetry(`${baseUrl}chat/completions`, apiKey, {
        model,
        messages,
        tools,
      });
      const msg = data?.choices?.[0]?.message || {};
      const out = { role: "assistant", content: msg.content || "" };
      if (Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0) {
        out.tool_calls = msg.tool_calls.map((tc, i) => ({
          ...tc,
          id: tc.id || `call_${i}`,
          type: "function",
          function: { ...tc.function, arguments: tc.function?.arguments || "{}" },
        }));
      }
      return out;
    },
    async embed(text) {
      const data = await fetchJsonWithRetry(`${baseUrl}embeddings`, apiKey, {
        model: embeddingModel,
        input: [text],
      });
      const vec = data?.data?.[0]?.embedding;
      if (!Array.isArray(vec)) {
        throw new UpstreamError(502, "upstream_llm_error", "Embedding response was malformed.");
      }
      return vec;
    },
  };
}

async function executeToolCall(name, rawArgs, embedFn) {
  let args = {};
  if (rawArgs) {
    try {
      args = JSON.parse(rawArgs);
    } catch {
      return { args: {}, result: { error: "Tool arguments were not valid JSON" } };
    }
    if (!args || typeof args !== "object" || Array.isArray(args)) {
      return { args, result: { error: "Tool arguments must be a JSON object" } };
    }
  }

  switch (name) {
    case "lookup_order_status":
      if (!args.order_id || typeof args.order_id !== "string") {
        return { args, result: { error: "Invalid arguments", details: ["order_id: required non-empty string"] } };
      }
      return { args, result: lookupOrderStatus(args.order_id) };
    case "lookup_customer":
      if (!args.email || typeof args.email !== "string" || args.email.length < 3) {
        return { args, result: { error: "Invalid arguments", details: ["email: required string"] } };
      }
      return { args, result: lookupCustomer(args.email) };
    case "classify_ticket_category":
      if (!args.text || typeof args.text !== "string") {
        return { args, result: { error: "Invalid arguments", details: ["text: required non-empty string"] } };
      }
      return { args, result: classifyTicketCategory(args.text) };
    case "check_claim_eligibility":
      if (!args.order_id || typeof args.order_id !== "string") {
        return { args, result: { error: "Invalid arguments", details: ["order_id: required non-empty string"] } };
      }
      return { args, result: checkClaimEligibility(args.order_id) };
    case "lookup_lot_coa":
      if (!args.lot_no || typeof args.lot_no !== "string") {
        return { args, result: { error: "Invalid arguments", details: ["lot_no: required non-empty string"] } };
      }
      return { args, result: lookupLotCoa(args.lot_no) };
    case "escalate_to_human":
      if (!args.reason || typeof args.reason !== "string" || args.reason.trim().length < 5) {
        return { args, result: { error: "Invalid arguments", details: ["reason: required string (min 5 chars)"] } };
      }
      return { args, result: escalateToHuman(args.reason, args.priority || "normal", args.order_id || null) };
    case "search_policy_docs":
      if (!args.query || typeof args.query !== "string" || args.query.trim().length < 2) {
        return { args, result: { error: "Invalid arguments", details: ["query: required string (min 2 chars)"] } };
      }
      return { args, result: await searchPolicyDocs(args.query, args.top_k ?? 3, embedFn) };
    default:
      return { args: {}, result: { error: `Unknown tool '${name}'`, available_tools: [...INTERNAL_TOOL_NAMES].sort() } };
  }
}

export async function triageTicket(ticket, llmClient, maxSteps = 6) {
  const prompt = [
    `Support Ticket: ${ticket.ticket_id}`,
    `From: ${ticket.customer_email || "Not provided"}`,
    `Order ID: ${ticket.order_id || "Not provided"}`,
    `Subject: ${ticket.subject}`,
    "",
    ticket.body,
  ].join("\n");

  const messages = [
    { role: "system", content: SYSTEM_PROMPT },
    { role: "user", content: prompt },
  ];
  const toolRecords = [];
  let answer = "";
  let steps = 0;
  let hitStepLimit = false;

  for (let step = 1; step <= maxSteps; step++) {
    steps = step;
    const reply = await llmClient.chat(messages, TOOL_SCHEMAS);
    messages.push(reply);
    const toolCalls = reply.tool_calls || [];
    if (toolCalls.length === 0) {
      answer = reply.content || "";
      break;
    }

    for (const call of toolCalls) {
      const fnName = call.function?.name || "";
      const rawArgs = call.function?.arguments || "";
      const { args, result } = await executeToolCall(fnName, rawArgs, llmClient.embed);
      toolRecords.push({ name: fnName, arguments: args, result });
      messages.push({
        role: "tool",
        tool_call_id: call.id,
        content: JSON.stringify(result),
      });
    }

    if (step === maxSteps) {
      hitStepLimit = true;
      answer =
        "I couldn't complete your request within the allowed number of steps. Please try again or provide more specific order details, or a human support specialist will follow up.";
    }
  }

  let category = "unclassified";
  let categoryConfidence = "none";
  let escalated = false;
  let escalationTeam = null;
  let escalationReason = null;
  const retrievedChunks = [];
  const seenChunkIds = new Set();

  for (const rec of toolRecords) {
    if (rec.name === "classify_ticket_category" && rec.result?.category) {
      category = rec.result.category;
      categoryConfidence = rec.result.confidence || "unknown";
    } else if (rec.name === "escalate_to_human" && rec.result?.escalated === true) {
      escalated = true;
      escalationTeam = rec.result.assigned_team || null;
      escalationReason = rec.result.reason || null;
    } else if (rec.name === "search_policy_docs" && Array.isArray(rec.result?.results)) {
      for (const ch of rec.result.results) {
        if (ch.chunk_id && !seenChunkIds.has(ch.chunk_id)) {
          seenChunkIds.add(ch.chunk_id);
          retrievedChunks.push({
            chunk_id: ch.chunk_id,
            source: ch.source ?? null,
            section: ch.section ?? null,
            score: ch.score ?? null,
            text: ch.text ?? null,
          });
        }
      }
    }
  }

  const toolsCalled = toolRecords.map((r) => r.name);
  const citedChunks = extractCitations(answer);
  const guarded = applyTriageGuardrails({
    subject: ticket.subject,
    body: ticket.body,
    order_id: ticket.order_id,
    category,
    category_confidence: categoryConfidence,
    tools_called: toolsCalled,
    escalated,
    escalation_team: escalationTeam,
    escalation_reason: escalationReason,
    draft_reply: answer,
    hit_step_limit: hitStepLimit,
    policy_chunks_retrieved: retrievedChunks,
    cited_chunks: citedChunks,
  });

  const finalCitedChunks = extractCitations(guarded.draft_reply);
  const finalUnverified = guarded.unverified_citations.filter((c) => finalCitedChunks.includes(c));

  if ((category === "unclassified" || category === "other") && (categoryConfidence === "none" || categoryConfidence === "low") && !guarded.escalated) {
    if (isConversationalMessage(ticket.subject, ticket.body)) {
      category = "general";
      categoryConfidence = "high";
    } else if (isOutOfScopeDecline(ticket.subject, ticket.body, guarded.draft_reply)) {
      category = "other";
      categoryConfidence = "high";
    }
  }

  return {
    ticket_id: ticket.ticket_id,
    subject: ticket.subject,
    category,
    category_confidence: categoryConfidence,
    tools_called: toolsCalled,
    policy_chunks_retrieved: retrievedChunks,
    cited_chunks: finalCitedChunks,
    unverified_citations: finalUnverified,
    escalated: guarded.escalated,
    escalation_team: guarded.escalation_team,
    escalation_reason: guarded.escalation_reason,
    guardrail_triggered: guarded.guardrail_triggered,
    guardrail_reasons: guarded.guardrail_reasons,
    steps,
    hit_step_limit: hitStepLimit,
    draft_reply: guarded.draft_reply,
  };
}
