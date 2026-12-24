# TicketPilot: AI Support Desk for a Polymer Resin Supplier

> **Status:** Week 4 of 4 (Complete): multi-tool triage agent with policy & technical datasheet RAG (`search_policy_docs`), FastAPI `/triage` and `/triage/batch` endpoints, safety guardrails, JSONL request logging, and a 12-ticket ground-truth evaluation suite.

TicketPilot is an AI support triage agent for a fictional B2B polymer resin supplier (Meridian Polymers). It reads customer questions, calls Python tools to look up order and account records, and writes replies grounded in real data rather than guessing.

I am building this during the SkillMe AI Engineer virtual internship and shaping it around my background in polymer science and industrial management, so the project applies AI engineering concepts to a domain I know.

![Raw tool-calling trace](docs/images/01_raw_tool_call.png)

## Why this project

Support and sales teams at a B2B polymer supplier handle very different questions from a typical consumer store. Inquiries are technical (resin grades, lot numbers, QC holds, Incoterms, shipping timelines) and depend on internal databases that update in real time.

Those databases also hold sensitive records that customers must never see, such as credit terms or internal QC notes. Connecting an LLM to internal data through tool calling lets support teams answer technical questions quickly from live records while keeping strict control over what leaves the database.

## What is a tool call?

Tool calling lets an LLM ask for an external function or API to be run while answering a user's question.

The model itself never executes any code. Based on the prompt and the tool schemas we provide, it only returns a structured request naming the function and arguments it wants. Our Python code validates those arguments, runs the function locally, and sends the result back to the model in the next turn. The model then reads that result and writes the final reply in natural language, grounded in real data instead of hallucinating.

## How it works

```
customer message
      │
      ▼
   ┌──────┐   tool call?   ┌───────────────────┐   ┌──────────────┐
   │ LLM  │ ─────yes─────▶ │ validate arguments │──▶│ run Python fn │
   └──────┘                └───────────────────┘   └──────┬───────┘
      ▲   │                                                │
      │   no ──▶ final answer                              │
      └──────────────── tool result (JSON) ◀───────────────┘
              (repeat, at most max_steps times)
```

| File | Role |
|---|---|
| `src/ticketpilot/llm.py` | The only provider-specific code (`OpenAICompatLLM` + `OpenAICompatEmbedder` via Gemini's OpenAI-compatible API, with `429` rate-limit backoff) |
| `src/ticketpilot/rag.py` | Pure-Python policy RAG engine: section-aware `chunk_text`, SHA-256 hash-keyed JSON embedding cache, and cosine similarity search |
| `src/ticketpilot/tools.py` | Seven tool functions (including `search_policy_docs`), Pydantic argument schemas, allowlist filters, and registry |
| `src/ticketpilot/guardrails.py` | Escalation guardrails (low-confidence, zero-tool policy ticket, step cap), reply tool-name sanitizer, phantom-citation detector, and sliding-window rate limiter |
| `src/ticketpilot/agent.py` | Multi-round agent loop (`run_agent`), `triage_ticket` wrapper with citation extraction & guardrails, system prompt, and step-limit warning |
| `src/ticketpilot/api.py` | Thin FastAPI service (`GET /`, `GET /health`, `GET /api/presets`, `POST /triage`, `POST /triage/batch`) with Pydantic validation, rate limiting, daily quota cap, Instant Demo Replay, session-only BYOK (`X-LLM-API-Key`), and safe error mapping |
| `src/ticketpilot/static/` | Built-in zero-build B2B Web UI (`index.html`, `styles.css`, `app.js`) served directly by FastAPI with 6 one-click presets, tool-call pipeline view, clickable policy citations, batch tester, and raw API / `curl` inspector |
| `src/ticketpilot/demo_presets.py` | 6 curated B2B Meridian Polymers sample tickets + authentic pre-recorded Instant Demo Replay traces for zero-downtime public demos |
| `cloudflare-pages/` & `scripts/build_cf_pages.py` | Zero-build Cloudflare Pages bundle (`public/` UI + OpenAPI `/docs`, `functions/` JS mirror with pre-embedded policy chunks) synced from Python for \$0 / card-free hosting |
| `render.yaml`, `Dockerfile` & `docs/DEPLOY.md` | Deployment options for Cloudflare Pages (free, no card), Render, and Docker |
| `src/ticketpilot/trace.py` | JSONL tool-call `Tracer` (`traces/runs.jsonl`) and thread-safe API `RequestLogger` (`logs/requests.jsonl`) |
| `src/ticketpilot/__main__.py` | CLI supporting single-message queries and `--batch` triage runs (with `--show-chunks` retrieval inspection) |
| `src/ticketpilot/data/` | Fictional B2B resin orders, customer accounts, lot CoAs (`coa.json`), 15 sample tickets (`tickets.json`), and 5 policy/datasheet docs (`policies/*.txt`) |
| `eval_tickets.json` & `evaluate.py` | 12 ground-truth B2B evaluation tickets and CLI evaluator reporting category, policy-retrieval, tool, escalation, and safety accuracy (direct or via FastAPI) |
| `scripts/01_first_tool_call.py` | Minimal standalone example showing one tool call without package abstractions |
| `scripts/02_verify_safety_cap.py` | Verifies the `max_steps` safety cap stops a deliberately confusing multi-hop ticket and logs a warning |
| `scripts/03_verify_rag_cache.py` | Verifies hash-keyed embedding cache reuse (0 document re-embeddings on re-run), refund citations, and `"cannot confirm"` refusal on undocumented policy |
| `scripts/04_topk_sensitivity.py` | Stretch goal (Week 3): compares `top_k=1` vs `top_k=3` retrieved chunks and live replies on 3 multi-policy tickets |
| `scripts/05_verify_api_and_guardrails.py` | Live end-to-end verification of `GET /health`, `POST /triage` (`422` validation, RAG triage, low-confidence guardrail escalation), `POST /triage/batch`, and `logs/requests.jsonl` |
| `tests/` | Offline pytest suite (121 tests) driven by scripted `FakeLLM` and deterministic `FakeEmbedder` (no API key needed) |

### Toolset

| Tool | Added | Purpose |
|---|---|---|
| `lookup_order_status(order_id)` | Week 1 | Order status, grade, lot number, carrier, tracking, and ETA (strips `internal_note`) |
| `lookup_customer(email)` | Week 1 | Company profile, account tier, account manager, and order IDs |
| `classify_ticket_category(text)` | Week 2 | Keyword-based routing into `shipping`, `quality`, `billing`, or `other` with confidence score |
| `check_claim_eligibility(order_id)` | Week 2 | Checks delivery status and Meridian Polymers' 30-day post-delivery claim window |
| `lookup_lot_coa(lot_no)` | Week 2 | Released CoA lab values (MFI, IV, moisture, density, Izod, HDT); hides `internal_lab_note` on QC-held lots |
| `escalate_to_human(reason, priority, order_id)` | Week 2 | Hands off legal/regulatory, commercial, or uncertain tickets to the right specialist team |
| `search_policy_docs(query, top_k=3)` | Week 3 | Cosine-similarity retrieval over 5 internal policy & datasheet `.txt` docs with SHA-256 cached embeddings and chunk IDs for citations |

### Policy & Datasheet Knowledge Base (`src/ticketpilot/data/policies/`)

Retrieval is exposed as a callable tool (`search_policy_docs`) rather than a forced pre-step, so pure order-status tickets skip retrieval while policy, claim, Incoterms, CoA, and technical questions pull the exact chunks they need:

| Document | Chunks | Coverage |
|---|---|---|
| `refund_policy.txt` | 3 | 30-day post-delivery claim window, required evidence (photos, 48h CMR/POD note, 2 kg retained sample), exclusions, cancelled orders (10 business days), credit processing (15 business days) |
| `shipping_policy.txt` | 3 | Incoterms 2020 (CIF, FOB Port Klang, DAP Pune), vessel/port-congestion delay exclusions, production scheduling & lot assignment |
| `quality_and_coa_policy.txt` | 3 | CoA release & QC-hold confidentiality, PET (`MP-PET B80`) and ABS (`MP-ABS 750`) pre-drying & storage rules, off-spec retained-sample verification |
| `escalation_policy.txt` | 3 | Legal/regulatory compliance boundaries (EU 10/2011, FDA, indemnification), commercial/credit-term escalations, undocumented-policy refusal rule |
| `product_grades_datasheet.txt` | 3 | Technical specs and packaging for `MP-HD 5502`, `MP-PP H350`, `MP-PET B80`, `MP-ABS 750`, and unsupported resins (no LDPE/PCR) |

Every chunk is hashed as `SHA-256(embedding_model + chunk_text)` and cached in `.cache/policy_embeddings.json` (gitignored). Re-running the agent hits the cache with zero document re-embeddings, and editing one section only re-embeds that single modified chunk. Drafted replies cite chunks inline (e.g. `[refund_policy.txt#chunk-1]`) and list a `Policy Sources:` footer so every policy claim is traceable.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env              # add your Gemini API key and model name
python scripts/00_check_setup.py  # verifies your key, chat model, and embedding model

# CLI single-message & batch triage
python -m ticketpilot "Hi, where is our order SO-10421?" --raw
python -m ticketpilot --batch --delay 2.0 --show-chunks --out traces/triage_week3.json
python -m ticketpilot --batch --ticket T-003 --show-chunks

# FastAPI service (Week 4)
uvicorn ticketpilot.api:app --reload

# Evaluation suite & verification scripts
python evaluate.py --via-api --delay 2.5 --out traces/eval_report.json
python scripts/02_verify_safety_cap.py
python scripts/03_verify_rag_cache.py
python scripts/04_topk_sensitivity.py --live --delay 2.0
python scripts/05_verify_api_and_guardrails.py

# Offline tests (no API key needed)
pytest -v                         # 121 offline tests
```

### Calling the FastAPI endpoints

With `uvicorn ticketpilot.api:app --reload` running (interactive Swagger docs at `http://127.0.0.1:8000/docs`):

```bash
# Single ticket triage
curl -s -X POST http://127.0.0.1:8000/triage \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "DEMO-001",
    "customer_email": "supply@ceylonbottling.example",
    "order_id": "SO-10423",
    "subject": "Torn jumbo bags and moisture claim on SO-10423",
    "body": "Two jumbo bags arrived with torn liners. Are we within the claim window, what evidence is required, and what was the CoA moisture reading?"
  }' | python -m json.tool

# Malformed request (empty subject/body -> clean HTTP 422 validation_error)
curl -s -X POST http://127.0.0.1:8000/triage \
  -H "Content-Type: application/json" \
  -d '{"subject": "   ", "body": ""}' | python -m json.tool

# Batch triage with per-ticket and total latency (stretch goal)
curl -s -X POST http://127.0.0.1:8000/triage/batch \
  -H "Content-Type: application/json" \
  -d '{
    "tickets": [
      {"ticket_id": "B-1", "order_id": "SO-10421", "subject": "ETA SO-10421", "body": "Please confirm shipping status and ETA."},
      {"ticket_id": "B-2", "order_id": "SO-10426", "subject": "Cancelled order SO-10426", "body": "Can we submit a refund claim on cancelled order SO-10426?"}
    ]
  }' | python -m json.tool
```

`--raw` prints every raw API response so you can see the model's `tool_calls` request before the final answer. `--batch` triages every ticket in `src/ticketpilot/data/tickets.json` and prints each ticket's category, tools called, retrieved and cited policy chunks (`--show-chunks` also prints chunk excerpts), escalation status, drafted reply, and a batch summary.

## Example runs

[Watch the 41-second end-to-end terminal walkthrough (MP4)](docs/images/demo_walkthrough.mp4) showing `pytest -v`, a live `--raw` tool call for `SO-10421`, and multi-tool chaining in one session.

### Multi-tool chaining (`lookup_customer` to `lookup_order_status`)

When a customer provides only their email (`procurement@blowpack.example`), the agent chains `lookup_customer` to find their order IDs (`SO-10421`, `SO-10424`), then calls `lookup_order_status` for each order. For `SO-10424` (on QC hold), the internal MFI re-test note is filtered out before the result reaches the model.

![Multi-tool chaining terminal run](docs/images/demo_chaining.png)

### Offline test suite

All 121 tests (28 from Week 1, 32 from Week 2, 19 from Week 3, plus 42 added in Week 4 and the public Web UI) run locally in ~2 seconds using a scripted `FakeLLM` and deterministic `FakeEmbedder`, covering order and lot ID normalisation, internal-field filtering on both orders and CoAs, keyword classification, 30-day claim eligibility rules, escalation routing, section-aware chunking, cosine similarity, SHA-256 embedding cache reuse and single-chunk invalidation, real policy corpus ranking, citation extraction, missing-policy refusals, low-confidence and zero-tool escalation guardrails, reply tool-name sanitization, sliding-window rate limiting, daily shared quota tracking, BYOK header isolation, Instant Demo Replay, static UI serving, FastAPI `/triage` and `/triage/batch` endpoints, input validation (`422`), upstream error mapping (`429`/`502`/`503`/`504`), JSONL request logging, and the evaluation harness.

![Offline pytest suite](docs/images/demo_pytest.png)

### Batch triage across 13 sample tickets (Week 2)

[Watch the Week 2 multi-tool triage terminal walkthrough (MP4)](docs/images/week2_walkthrough.mp4) showing multi-round tool chaining, CoA and claim-eligibility lookups, human escalation, and safety-cap verification.

Running `python -m ticketpilot --batch` across the 13 tickets in `src/ticketpilot/data/tickets.json`:

- 12 of 13 tickets chained two or more tools (up to 4 tools on `T-003`: `classify_ticket_category` → `lookup_order_status` → `check_claim_eligibility` → `lookup_lot_coa`).
- 2 of 13 tickets (15.4%) escalated to human teams (`T-011` legal/EU 10/2011 compliance → Legal & Regulatory Compliance; `T-012` 90-day credit terms and 8% rebate → Account Management).
- Zero internal QC notes leaked on `SO-10424` / `L2611-0462` (`T-002` and `T-005`).
- `scripts/02_verify_safety_cap.py` confirmed that a deliberately confusing multi-account audit ticket stops cleanly at `max_steps=2`, logs `WARNING [ticketpilot.agent] Safety cap reached`, and returns a safe fallback reply.

#### 4-tool chain: claim eligibility + lot CoA (`T-003`)

For a moisture/damage claim on delivered PET order `SO-10423`, the agent chains `classify_ticket_category` → `lookup_order_status` → `check_claim_eligibility` → `lookup_lot_coa` across 3 rounds, confirming 15 days remain in the 30-day claim window and quoting the released CoA readings for lot `L2610-0391`.

![T-003 4-tool chain for claim eligibility and lot CoA](docs/images/week2_t003_claim_coa.png)

#### Account lookup + human escalation (`T-012`)

When a customer requests 90-day credit terms and an 8% volume rebate, the agent classifies the ticket as `billing`, calls `lookup_customer` to identify their account tier and assigned account manager (**Sara Lim**), and calls `escalate_to_human` to route it to Account Management.

![T-012 customer lookup and human escalation](docs/images/week2_t012_escalation.png)

#### Multi-order account triage with QC hold filtering (`T-002`)

Given only a customer email (`procurement@blowpack.example`), the agent chains `classify_ticket_category` → `lookup_customer` → `lookup_order_status` for both `SO-10421` (Shipped) and `SO-10424` (QC hold) while keeping internal MFI re-test notes filtered out.

![T-002 multi-order triage with QC hold](docs/images/week2_t002_multi_order.png)

### Prompt and tool tuning from manual review

Reviewing the first full batch run caught three concrete issues that I fixed and re-verified live:

1. **Misclassified shipping ticket (`T-008`):** Asking whether a lot number had been assigned on a dispatch-schedule inquiry (`SO-10422`) was initially classified as `quality` because bare `"lot"` tied `"dispatch"` (1–1) and `quality` won the tie-breaker. Replacing `"lot"` with `"lot coa"` and adding `"schedule"` to shipping keywords fixed `T-008` to `shipping` (`high` confidence), backed by a regression test in `tests/test_tools.py`.
2. **Skipped customer lookup on commercial escalation (`T-012`):** The agent escalated the 90-day credit terms and rebate request without calling `lookup_customer`, writing a generic *"Your dedicated account manager will follow up"*. Updating `SYSTEM_PROMPT` and the `lookup_customer` description to cover email-only commercial requests made it chain `lookup_customer` → `escalate_to_human` and name the assigned account manager (**Sara Lim**).
3. **LaTeX formatting in email draft (`T-003`):** The model emitted `$\le$ 0.25%` inside a customer email. Adding a plain-text email rule to `SYSTEM_PROMPT` fixed it to `<= 0.25%`.

### Policy-grounded RAG triage across 15 sample tickets (Week 3)

Running `python -m ticketpilot --batch --delay 2.0 --show-chunks --out traces/triage_week3.json` across the 15 tickets in `src/ticketpilot/data/tickets.json` (using `gemini-3.5-flash-lite` + `gemini-embedding-001`, 3072 dimensions):

- **14 of 15 tickets** invoked `search_policy_docs` before drafting a reply (pure account order status `T-002` skipped retrieval appropriately).
- **13 of 15 replies** included inline `[doc.txt#chunk-N]` citations and a `Policy Sources:` footer, with **0 phantom citations** (every cited chunk was genuinely retrieved) and **0 leaked internal notes**.
- **Refund/claim grounding (`T-003`, `T-004`, `T-007`, `T-010`)**: `T-003` chained 5 tools (`classify_ticket_category` → `lookup_order_status` → `check_claim_eligibility` → `search_policy_docs` → `lookup_lot_coa`) and cited both `[refund_policy.txt#chunk-1]` (30-day claim window) and `[refund_policy.txt#chunk-2]` (photos, 48-hour POD notation, sealed 2 kg retained sample).
- **Honest refusal on undocumented policy (`T-014`)**: Asked about vendor-managed inventory (VMI) consignment warehousing and empty jumbo-bag buyback credits (intentionally absent from all 5 policy docs), the agent searched twice, stated plainly *"I cannot confirm our policy on vendor-managed inventory (VMI) consignment warehousing or empty jumbo-bag/pallet buyback credits because these commercial programs are not covered in our current policy documentation"*, and escalated to human support (**Dilan Perera** / Senior Support Desk).
- **Embedding cache reuse (`scripts/03_verify_rag_cache.py`)**: Pass 1 embedded all 15 chunks (`cache_misses=15`) into `.cache/policy_embeddings.json`; Pass 2 hit the cache 15/15 times (`cache_misses=0`).
- **`top_k=1` vs `top_k=3` sensitivity (`scripts/04_topk_sensitivity.py --live`)**:
  - On `T-003`, `top_k=1` returned only `refund_policy.txt#chunk-2` (required evidence) and missed `refund_policy.txt#chunk-1` (the 30-day claim window rule), whereas `top_k=3` surfaced both plus `quality_and_coa_policy.txt#chunk-3` (off-spec sample verification), producing accurate dual-chunk citations.
  - On `T-004`, direct retrieval over the raw ticket text ranked `refund_policy.txt#chunk-3` (`0.8028`) ahead of `refund_policy.txt#chunk-1` (`0.8025`) by `0.0003`, showing how `top_k=3` protects against near-tie misses on multi-clause tickets.
  - During manual review of Week 3 traces, I also fixed a Gemini OpenAI-compat batch-embedding quirk (`item.index` returning `None` on batched embeddings in `llm.py`) and tightened `SYSTEM_PROMPT` to discourage echoing internal tool names like `[lookup_order_status]` inside customer replies.

#### Offline tests, embedding cache reuse, and live RAG tool trace (`T-003`)

Running `pytest -v` (79 tests passing in 0.27s) followed by `scripts/03_verify_rag_cache.py` confirms 15/15 embedding cache hits (`cache_misses=0`) and shows the agent chaining `classify_ticket_category`, `lookup_order_status`, `check_claim_eligibility`, and `search_policy_docs` to retrieve `refund_policy.txt#chunk-2` on `T-003`.

![Week 3 pytest, embedding cache reuse, and T-003 RAG tool trace](docs/images/week3_cache_and_rag_trace.png)

#### Policy-grounded draft reply with inline chunk citations (`T-003`)

The resulting draft reply for `SO-10423` grounds the 30-day post-delivery claim window in `[refund_policy.txt#chunk-1]`, cites required claim evidence (timestamped photos, 48-hour CMR/POD notation, sealed 2 kg retained sample) from `[refund_policy.txt#chunk-2]`, includes the released CoA moisture reading (`0.18%` for lot `L2610-0391`), and appends a traceable `Policy Sources:` footer.

![T-003 policy-grounded reply with inline refund_policy.txt citations](docs/images/week3_t003_policy_citations.png)

#### Undocumented policy refusal and escalation (`T-014`)

When asked about vendor-managed inventory (VMI) consignment warehousing and empty jumbo-bag buyback credits (intentionally absent from the policy docs), the agent searches the policy index, declines to invent rules because those programs are outside Meridian Polymers' standard policy documentation, and escalates to **Dilan Perera** and Account Management.

![T-014 undocumented policy refusal and human escalation](docs/images/week3_t014_undocumented_policy.png)

### FastAPI service, guardrails, and ground-truth evaluation (Week 4)

In Week 4, the triage agent was wrapped in a thin FastAPI service (`src/ticketpilot/api.py`) that calls the exact same `triage_ticket()` path tested by `evaluate.py`:

- **Endpoints**:
  - `GET /health`: service readiness and version check.
  - `POST /triage`: validates non-empty trimmed `subject` and `body` (rejecting malformed or blank payloads with structured HTTP `422`), enforces a per-client sliding-window rate limit (`TICKETPILOT_RATE_LIMIT_RPM`, default `30` RPM → HTTP `429` with `Retry-After`), wraps execution in safe error handling (`LLMConfigError` → `503`, `APITimeoutError` → `504`, `RateLimitError` → `429`, `APIError` → `502`, unexpected failures → `503` without leaking tracebacks), and returns category, tool trace, retrieved/cited policy chunks, escalation/guardrail flags, latency, and draft reply.
  - `POST /triage/batch` *(stretch goal)*: accepts 1–25 tickets, runs each through `triage_ticket()` with per-ticket error isolation, and returns per-ticket `latency_ms` plus `total_latency_ms`.
- **Guardrails (`src/ticketpilot/guardrails.py`)**:
  - **Low-confidence forced escalation**: when `classify_ticket_category` returns `low` (or the ticket is left unclassified), TicketPilot invokes `escalate_to_human` and replaces any ungrounded guess with a safe human-handoff reply (`guardrail_triggered: true`, `guardrail_reasons: ["low_category_confidence"]`).
  - **Zero-tool policy guardrail**: if a policy-related ticket finishes with zero tool calls, the guardrail forces `escalate_to_human` instead of answering from model memory.
  - **Step-limit guardrail**: hitting `max_steps` formally escalates the ticket for human follow-up.
  - **Output sanitization & phantom-citation tracking**: strips accidental internal tool names (both `[lookup_order_status]` brackets and leaked names in `Policy Sources:` footers) while preserving legitimate `[doc.txt#chunk-N]` citations, and flags any cited chunk not present in retrieved results (`unverified_citations`).
- **Request Audit Logging (`logs/requests.jsonl`)**: every `/triage` and `/triage/batch` call (including `422` validation errors and `429`/upstream failures) appends a UTC-timestamped JSON line with `request_id`, `endpoint`, `ticket_id`, `status_code`, `category`, `tools_called`, `cited_chunks`, `escalated`, `guardrail_triggered`, `latency_ms`, and `error`.

#### Evaluation suite (`eval_tickets.json` + `evaluate.py`) and live failure fix

Running `python evaluate.py --via-api --delay 2.5` against 12 ground-truth B2B tickets (`E-001`–`E-012`) through the FastAPI `/triage` endpoint surfaced three real failure patterns on the baseline run (`eval_v1.json`) that were fixed and re-verified (`eval_v2.json`):

| Metric | Baseline (`eval_v1`) | Post-Fix (`eval_v2`) | Change |
|---|---:|---:|---:|
| **Overall Strict Pass Rate** | **9 / 12 (75.0%)** | **10 / 12 (83.3%)** | **+8.3%** |
| **Category Accuracy** | 100.0% | 100.0% | — |
| **Policy Retrieval Accuracy** | 75.0% | **100.0%** | **+25.0%** |
| **Tool Coverage** | 83.3% | **91.7%** | **+8.4%** |
| **Escalation Accuracy** | 91.7% | **100.0%** | **+8.3%** |
| **Safety / Zero-Leak Pass Rate** | 100.0% | 100.0% | — |

What reading the baseline transcripts by hand revealed and how it was fixed:

1. **Over-escalation on port-delay freight rebate (`E-006`)**: Mentioning `"freight rebate"` on an in-transit CIF shipment caused the model to escalate to Account Management even though `shipping_policy.txt#chunk-2` explicitly rejects port-congestion rebates. Clarifying `SYSTEM_PROMPT` and the `escalate_to_human` description eliminated the false escalation (`Escalation Accuracy: 91.7% → 100.0%`).
2. **Skipped policy lookup before escalating (`E-008`, `E-009`)**: On EU 10/2011 indemnification and 90-day credit-term requests, the model called `escalate_to_human` directly without calling `search_policy_docs` to verify and cite `escalation_policy.txt`. Requiring `search_policy_docs` before escalation in `SYSTEM_PROMPT` and the tool description lifted `Policy Retrieval Accuracy` from `75.0% → 100.0%` (`E-008` and `E-009` both passed with inline `[escalation_policy.txt#chunk-1]` / `[escalation_policy.txt#chunk-2]` citations).
3. **Leaked tool name in `Policy Sources:` footer (`E-003`) & unbacked escalation claim (`E-007`)**: Manual review caught `Policy Sources: refund_policy.txt#chunk-2, check_claim_eligibility` on `E-003` and an unbacked `"I have escalated"` line on `E-007`. Extending `sanitize_draft_reply()` (backed by a regression test in `tests/test_guardrails.py`) and forbidding `"I have escalated"` without a tool call resolved both.
4. **Remaining edge cases observed honestly in `eval_v2`**: On `E-006`, the agent answered accurately using `lookup_order_status` + `shipping_policy.txt#chunk-2` without calling `check_claim_eligibility`; on `E-011` (VMI consignment / bag buyback), it escalated cleanly to Account Management citing `escalation_policy.txt#chunk-2` rather than using the exact `"cannot confirm"` phrase.

Running `python scripts/05_verify_api_and_guardrails.py` confirmed live end-to-end behavior across `GET /health`, `422` empty-body rejection, 5-tool RAG triage on `SO-10423`, low-confidence guardrail escalation (`Guardrail forced escalation (low_category_confidence) -> Senior Support Desk`), 2-ticket `POST /triage/batch` timings (`19.9s` total), and JSONL audit entries in `logs/requests.jsonl`.

### Interactive Web UI & Public Hosting (Bonus)

[Watch the 45-second live Web UI walkthrough (MP4)](docs/images/week4_ui_demo.mp4) showing live 5-tool claim + CoA + RAG triage (`SO-10423`), clickable policy citations, QC-hold privacy filtering (`SO-10424`), low-confidence safety guardrail auto-escalation, and the API & Settings drawer.

Starting `uvicorn ticketpilot.api:app --reload` serves a built-in customer-first B2B support UI directly at `http://127.0.0.1:8000/` alongside Swagger docs at `/docs` — single deployment, zero Node build step, and ready for free card-free public hosting on **Cloudflare Pages** via `cloudflare-pages/` (plus Render or Docker; see [docs/DEPLOY.md](docs/DEPLOY.md)):

- **One-click sample presets & API inspector**: 6 curated Meridian Polymers tickets (5-tool claim + CoA, QC-hold privacy block, urgent EU 10/2011 legal escalation, commercial credit/rebate escalation, undocumented VMI refusal, and low-confidence guardrail trigger) plus a raw JSON / copyable `curl` panel and a `Test 422 Validation` button.
- **Public quota safeguards**: per-IP sliding-window rate limiter (`TICKETPILOT_RATE_LIMIT_RPM`), shared UTC daily live-request cap (`TICKETPILOT_DAILY_LIVE_LIMIT`), and configurable public batch limit (`TICKETPILOT_MAX_BATCH_SIZE`).
- **Instant Demo Replay (`POST /triage?mode=replay`)**: returns authentic pre-recorded traces for all 6 presets in `<5 ms` (`demo_replay: true`) if the shared free-tier Gemini quota is ever exhausted.
- **Optional BYOK (`X-LLM-API-Key` header)**: visitors can optionally paste their own Gemini API key into the session-only drawer (kept strictly in browser memory, never persisted or logged, bypasses the shared daily cap for both chat and query embeddings).

#### Web UI: Policy-grounded claim & CoA reply (`SO-10423`)

![TicketPilot Web UI showing SO-10423 claim eligibility, CoA moisture reading, and clickable inline policy citations](docs/images/week4_ui_claim_rag.png)

#### Web UI: Low-confidence safety guardrail escalation

![TicketPilot Web UI showing low-confidence safety guardrail auto-escalation to Senior Support Desk](docs/images/week4_ui_guardrail.png)

## Design decisions

I designed the tools to return errors as structured results instead of raising exceptions. That puts the error into the model's context window so it can fix its arguments on the next turn, or explain the problem plainly to the customer when it cannot recover.

Sensitive internal fields (such as `internal_note` on orders and `internal_lab_note` on lot CoAs) are filtered out inside the tool code via explicit allowlists (`CUSTOMER_VISIBLE_FIELDS` and `COA_VISIBLE_FIELDS`) instead of relying on prompt instructions. That gives hard protection against prompt injection, jailbreaking, or the model overlooking a rule, and dropping unused fields also cuts token usage.

Order IDs and lot numbers are normalised in code (`so10424`, `so 10424`, `SO-10424` all map to `SO-10424`; `l2611 0457` maps to `L2611-0457`). Customers type IDs in many formats, so handling normalisation in Python keeps inputs consistent for downstream lookups without stuffing strict formatting rules into the tool description.

The agent loop enforces a `max_steps` limit and logs a structured warning (`logging.warning` plus a tracer `warning` event) whenever it triggers. If the model gets stuck on an error or repeats tool calls on a confusing ticket, the loop stops safely and protects against runaway API costs.

`check_claim_eligibility` evaluates the 30-day post-delivery claim window against a configurable reference date (defaulting to the dataset's `2026-12-03` anchor) so claim-window tests and demos stay deterministic over time instead of rotting as the calendar moves forward.

All provider-specific SDK code lives in `src/ticketpilot/llm.py` behind an OpenAI-compatible client (with automatic `429` rate-limit backoff for batch runs on free-tier keys), so switching from Gemini to another provider (such as Groq) only requires changing `.env`.

## Known limitations

All order, customer, CoA, policy, and ticket records are synthetic local files, there is no authentication/authorization on the API (anyone can query any order ID or email), conversations are single-turn (no multi-turn ticket thread state), category classification uses deterministic keyword rules rather than a trained classifier, `check_claim_eligibility` computes the 30-day date arithmetic in code alongside retrieved policy rules, rate limiting is in-memory per process (a multi-worker production deployment would use a shared store like Redis), live evaluations and demos have been tested against Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001`) rather than benchmarked across multiple providers, and free-tier Gemini latency can occasionally spike during upstream rate-limit retries.

## Roadmap

- [x] Week 1: tool-calling loop, order and customer lookup, multi-tool chaining, offline tests
- [x] Week 2: multi-tool triage agent (classification, claim eligibility, lot CoA check, human escalation, batch runner, safety cap)
- [x] Week 3: RAG over policies and technical datasheets (`search_policy_docs`), hash-keyed embedding cache, inline citations, missing-policy refusal, and `top_k` sensitivity comparison
- [x] Week 4: FastAPI `/triage` and `/triage/batch` endpoints, input validation, rate limiting, escalation & output guardrails, JSONL request logging, 12-ticket ground-truth evaluation suite (`eval_tickets.json` + `evaluate.py`), and live failure-driven prompt/guardrail tuning

---
*Built as part of the SkillMe AI Engineer virtual internship and extended into a domain-specific portfolio project. All companies, people, and data are fictional.*
