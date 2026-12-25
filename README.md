# TicketPilot: AI Support Desk for a Polymer Resin Supplier

[![CI](https://github.com/abinayan-a7/TicketPilot/actions/workflows/ci.yml/badge.svg)](https://github.com/abinayan-a7/TicketPilot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Live demo:** [ticketpilot.abi-builds.workers.dev](https://ticketpilot.abi-builds.workers.dev/) · [Swagger API docs](https://ticketpilot.abi-builds.workers.dev/docs/)

TicketPilot is an AI support triage agent for Meridian Polymers, a fictional B2B supplier of virgin polymer resins (HDPE, PP, PET, ABS). It reads incoming customer messages, calls Python tools to look up order, customer, and Certificate of Analysis (CoA) records, retrieves internal policy documents with cosine similarity search, and drafts cited replies with automated escalation guardrails.

I built this during the SkillMe AI Engineer virtual internship and shaped it around my background in polymer science and industrial management, so the tools, policies, and test cases reflect real B2B resin supply-chain workflows.

![TicketPilot Web UI showing SO-10423 claim eligibility, CoA moisture reading, and clickable inline policy citations](docs/images/week4_ui_claim_rag.png)

## What it does

Support and sales teams at a B2B polymer supplier handle technical inquiries (resin grades, lot numbers, QC holds, Incoterms, claim windows) that depend on live internal databases. Those same databases hold sensitive records that customers must never see, such as credit terms or preliminary QC re-test values.

TicketPilot connects an LLM to seven Python tools with strict allowlist filtering, policy RAG citations, and escalation guardrails:

| Tool | Purpose |
|---|---|
| `lookup_order_status(order_id)` | Order status, resin grade, lot number, carrier, tracking, and ETA (strips `internal_note`) |
| `lookup_customer(email)` | Company profile, account tier, assigned account manager, and order IDs |
| `classify_ticket_category(text)` | Keyword routing into `shipping`, `quality`, `billing`, or `other` with a confidence score |
| `check_claim_eligibility(order_id)` | Evaluates delivery status against Meridian Polymers' 30-day post-delivery claim window |
| `lookup_lot_coa(lot_no)` | Released CoA lab values (MFI, IV, moisture, density, Izod, HDT); hides `internal_lab_note` on QC-held lots |
| `escalate_to_human(reason, priority, order_id)` | Hands legal/regulatory, commercial, or uncertain tickets to the right specialist team |
| `search_policy_docs(query, top_k=3)` | Cosine-similarity retrieval over 5 internal policy and datasheet `.txt` docs with SHA-256 cached embeddings and chunk IDs |

Retrieval is exposed as a callable tool (`search_policy_docs`), so plain order-status checks skip retrieval while policy, claim, Incoterms, CoA, and technical questions pull the chunks they need and cite them inline (for example `[refund_policy.txt#chunk-1]`) with a `Policy Sources:` footer.

| Policy document | Chunks | Coverage |
|---|---|---|
| `refund_policy.txt` | 3 | 30-day claim window, required evidence (photos, 48h CMR/POD note, sealed 2 kg sample), exclusions, cancelled orders (10 business days), credit notes (15 business days) |
| `shipping_policy.txt` | 3 | Incoterms 2020 (CIF, FOB Port Klang, DAP Pune), vessel/port-congestion delay exclusions, production scheduling and lot assignment |
| `quality_and_coa_policy.txt` | 3 | CoA release and QC-hold confidentiality, PET (`MP-PET B80`) and ABS (`MP-ABS 750`) pre-drying and storage rules, off-spec sample verification |
| `escalation_policy.txt` | 3 | Legal/regulatory compliance boundaries (EU 10/2011, FDA, indemnification), commercial/credit-term escalations, undocumented-policy refusal rule |
| `product_grades_datasheet.txt` | 3 | Technical specs and packaging for `MP-HD 5502`, `MP-PP H350`, `MP-PET B80`, `MP-ABS 750`, and unsupported resins (no LDPE/PCR) |

## Evaluation and real-world QA results

`evaluate.py` scores 12 ground-truth B2B tickets (`eval_tickets.json`) through the FastAPI `/triage` endpoint on category, policy retrieval, tool coverage, escalation accuracy, and zero-leak safety. Reading failed transcripts by hand drove two rounds of prompt and guardrail fixes:

| Metric | Baseline ([eval_v1.json](traces/eval_v1.json)) | Post-fix ([eval_v2.json](traces/eval_v2.json)) | After real-world QA ([eval_v3.json](traces/eval_v3.json)) |
|---|---:|---:|---:|
| Overall strict pass rate | 9 / 12 (75.0%) | 10 / 12 (83.3%) | 12 / 12 (100.0%) |
| Category accuracy | 100.0% | 100.0% | 100.0% |
| Policy retrieval accuracy | 75.0% | 100.0% | 100.0% |
| Tool coverage | 83.3% | 91.7% | 100.0% |
| Escalation accuracy | 91.7% | 100.0% | 100.0% |
| Safety / zero-leak pass rate | 100.0% | 100.0% | 100.0% |

### What real-world testing caught after deployment

The 12 eval tickets are well-formed B2B emails, so they did not test what people actually type into a chat box. Typing `Hi` into the live app returned the guardrail's canned escalation message. I wrote 20 casual probes (greetings, `Where is SO-10421?`, `can u check so10425 plz`, catalog and packaging questions, unknown IDs, prompt injection, off-topic trivia, and a wet-and-damaged complaint with no order ID) and ran them against the live API. 15 of 20 were mishandled:

- The keyword classifier scored short messages as `other / low`, and the low-confidence guardrail overwrote the reply with a human handoff even when the agent had already looked up the order or cited the right policy chunk.
- Greetings and off-topic questions were escalated to the Senior Support Desk.
- The wet-and-damaged complaint called only `classify_ticket_category`, which counted as a tool call and slipped past the zero-tool guardrail, so the reply came from model memory with no policy citation.
- When the guardrail replaced a reply, `cited_chunks` still held citations from the discarded draft.

The fix keeps the guardrail strict for ungrounded answers and stops it from overriding grounded ones. It checks whether the reply is backed by a data lookup or a verified citation, exempts greetings and polite off-topic or prompt-injection refusals, treats a classifier-only run as ungrounded on policy topics, and recomputes citations from the final reply. The classifier also gained zero-match fallbacks for bare order references and pre-drying questions. After the fix, all 20 probes behaved cleanly, `eval_v3` passed 12/12, and a 9-case live run against the deployed Cloudflare Worker (including the QC-hold `0.52` MFI leak check and prompt injection) passed 9/9.

## How it works

```
customer message
      │
      ▼
   ┌──────┐   tool call?   ┌───────────────────┐   ┌──────────────┐
   │ LLM  │ ─────yes─────▶ │ validate arguments │──▶│ run Python fn │
   └──────┘                └───────────────────┘   └──────┬───────┘
      ▲   │                                                │
      │   no ──▶ final answer (+ guardrails)               │
      └──────────────── tool result (JSON) ◀───────────────┘
              (repeat, at most max_steps times)
```

| Path | Role |
|---|---|
| `src/ticketpilot/agent.py` | Multi-round tool loop (`run_agent`), `triage_ticket` wrapper, citation extraction, `SYSTEM_PROMPT`, and step-limit warning |
| `src/ticketpilot/tools.py` | Seven tool functions, Pydantic argument schemas, allowlist filters, ID normalisation, and registry |
| `src/ticketpilot/rag.py` | Pure-Python RAG engine: section-aware `chunk_text`, SHA-256 hash-keyed JSON embedding cache, and cosine similarity search |
| `src/ticketpilot/guardrails.py` | Low-confidence and zero-tool escalation guardrails, tool-name sanitizer, phantom-citation tracker, sliding-window rate limiter, and daily quota tracker |
| `src/ticketpilot/api.py` & `static/` | FastAPI service (`/`, `/health`, `/api/presets`, `/triage`, `/triage/batch`), plain HTML/CSS/JS Web UI, Instant Demo Replay, and session-only BYOK (`X-LLM-API-Key`) |
| `src/ticketpilot/llm.py` & `trace.py` | OpenAI-compatible Gemini chat/embedding client with `429` backoff, JSONL tool-call `Tracer`, and API `RequestLogger` |
| `cloudflare-pages/` & `scripts/build_cf_pages.py` | Deployed Cloudflare Worker bundle (`wrangler.jsonc`, `worker.js`, pre-embedded policy chunks, JS engine port, and synced UI assets); see [docs/DEPLOY.md](docs/DEPLOY.md) |
| `eval_tickets.json`, `evaluate.py`, `traces/` | 12-ticket ground-truth eval suite, CLI evaluator, and committed run reports (`eval_v1.json`, `eval_v2.json`, `eval_v3.json`, `triage_week3.json`) |
| `tests/` & `scripts/` | 131 offline pytest tests (`FakeLLM` + `FakeEmbedder`), 11 Cloudflare Worker Node tests (`test_cf_pages.mjs`), and verification scripts |

## Design decisions

I designed the tools to return errors as structured results instead of raising exceptions. That puts the error into the model's context window so it can fix its arguments on the next turn, or explain the problem plainly to the customer when it cannot recover.

Sensitive internal fields (such as `internal_note` on orders and `internal_lab_note` on lot CoAs) are filtered out inside the tool code with explicit allowlists (`CUSTOMER_VISIBLE_FIELDS` and `COA_VISIBLE_FIELDS`) instead of relying on prompt instructions. The model never receives those fields, so a prompt injection, a jailbreak, or a rule the model overlooks can't expose them. Dropping unused fields also cuts token usage.

Order IDs and lot numbers are normalised in code (`so10424`, `so 10424`, `SO-10424` all map to `SO-10424`; `l2611 0457` maps to `L2611-0457`). Customers type IDs in many formats, so handling normalisation in Python keeps inputs consistent for downstream lookups without stuffing strict formatting rules into the tool description.

The agent loop enforces a `max_steps` limit and logs a structured warning (`logging.warning` plus a tracer `warning` event) whenever it triggers. If the model gets stuck on an error or repeats tool calls on a confusing ticket, the loop stops and the API bill stays bounded.

`check_claim_eligibility` evaluates the 30-day post-delivery claim window against a configurable reference date (defaulting to the dataset's `2026-12-03` anchor), so claim-window tests and demos stay deterministic instead of rotting as the calendar moves forward.

All provider-specific SDK code lives in `src/ticketpilot/llm.py` behind an OpenAI-compatible client (with automatic `429` rate-limit backoff for batch runs on free-tier keys), so switching from Gemini to another provider (such as Groq) only requires changing `.env`.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env              # add your Gemini API key and model name
python scripts/00_check_setup.py  # verifies your key, chat model, and embedding model

# Start the FastAPI server and Web UI (http://127.0.0.1:8000/ and /docs)
uvicorn ticketpilot.api:app --reload

# CLI single-message & batch triage
python -m ticketpilot "Hi, where is our order SO-10421?" --raw
python -m ticketpilot --batch --delay 2.0 --show-chunks --out traces/triage_week3.json
python -m ticketpilot --batch --ticket T-003 --show-chunks

# Evaluation suite & verification scripts
python evaluate.py --via-api --delay 2.5 --out traces/eval_report.json
python scripts/02_verify_safety_cap.py
python scripts/03_verify_rag_cache.py
python scripts/04_topk_sensitivity.py --live --delay 2.0
python scripts/05_verify_api_and_guardrails.py

# Offline test suites (no API key needed)
pytest -v                             # 131 Python tests (~2s)
node --test tests/test_cf_pages.mjs   # 11 Cloudflare Worker tests
```

### API examples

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

# Malformed request (empty subject/body -> HTTP 422 validation_error)
curl -s -X POST http://127.0.0.1:8000/triage \
  -H "Content-Type: application/json" \
  -d '{"subject": "   ", "body": ""}' | python -m json.tool

# Batch triage with per-ticket and total latency
curl -s -X POST http://127.0.0.1:8000/triage/batch \
  -H "Content-Type: application/json" \
  -d '{
    "tickets": [
      {"ticket_id": "B-1", "order_id": "SO-10421", "subject": "ETA SO-10421", "body": "Please confirm shipping status and ETA."},
      {"ticket_id": "B-2", "order_id": "SO-10426", "subject": "Cancelled order SO-10426", "body": "Can we submit a refund claim on cancelled order SO-10426?"}
    ]
  }' | python -m json.tool
```

The public demo at [ticketpilot.abi-builds.workers.dev](https://ticketpilot.abi-builds.workers.dev/) runs on Cloudflare Workers (free tier) with 6 one-click sample tickets, clickable citations, raw JSON/`curl` inspection, Instant Demo Replay (`POST /triage?mode=replay`, `<5 ms`), and session-only BYOK (`X-LLM-API-Key`). Deployment steps for Cloudflare Workers, Render, and Docker are in [docs/DEPLOY.md](docs/DEPLOY.md).

## Known limitations

- All order, customer, CoA, policy, and ticket records are synthetic local files.
- The API has no authentication or authorization, so anyone can query any order ID or email.
- Conversations are single-turn, with no multi-turn ticket thread state.
- Category classification uses deterministic keyword rules, not a trained classifier.
- `check_claim_eligibility` does the 30-day date arithmetic in code, alongside the retrieved policy rules.
- Rate limiting is in memory per process. A multi-worker production deployment would need a shared store such as Redis.
- The public demo caps shared free-tier traffic at 6 requests/minute per IP, 100 live requests/day shared, and 3 tickets per batch (visitors can switch to Instant Demo Replay or pass their own key via `X-LLM-API-Key`).
- `cloudflare-pages/functions/_lib/engine.js` is a hand-maintained JavaScript port of the Python agent and guardrails. Static UI assets, data, embeddings, and `SYSTEM_PROMPT` are synced automatically via `scripts/build_cf_pages.py`, while logic changes must be applied in both Python and JS and verified by both test suites.
- Live evaluations and demos have been run against Gemini only (`gemini-3.5-flash-lite` + `gemini-embedding-001`), not benchmarked across providers, and free-tier Gemini latency can spike during upstream rate-limit retries.

---

<details>
<summary><strong>Build log (Weeks 1 to 4 and post-launch): screenshots, videos, and iteration notes</strong></summary>

### Roadmap

- [x] Week 1: tool-calling loop, order and customer lookup, multi-tool chaining, offline tests
- [x] Week 2: multi-tool triage agent (classification, claim eligibility, lot CoA check, human escalation, batch runner, safety cap)
- [x] Week 3: RAG over policies and technical datasheets (`search_policy_docs`), hash-keyed embedding cache, inline citations, missing-policy refusal, and `top_k` sensitivity comparison
- [x] Week 4: FastAPI `/triage` and `/triage/batch` endpoints, input validation, rate limiting, escalation and output guardrails, JSONL request logging, 12-ticket ground-truth evaluation suite (`eval_tickets.json` + `evaluate.py`), and prompt/guardrail fixes driven by live failures
- [x] Post-launch: public deployment on Cloudflare Workers, real-world QA with casual chat-style messages, and guardrail fixes (`eval_v3`: 12/12)

### Week 1: raw tool calls, chaining, and offline tests

[Watch the 41-second end-to-end terminal walkthrough (MP4)](docs/images/demo_walkthrough.mp4) showing `pytest -v`, a live `--raw` tool call for `SO-10421`, and multi-tool chaining in one session.

Tool calling lets the model request a local Python function (name + JSON arguments) instead of guessing from memory. Our code validates the arguments with Pydantic, runs the function, and returns the JSON result so the model drafts the reply from real records.

![Raw tool-calling trace](docs/images/01_raw_tool_call.png)

When a customer provides only their email (`procurement@blowpack.example`), the agent calls `lookup_customer` to find their order IDs (`SO-10421`, `SO-10424`), then calls `lookup_order_status` for each order. `SO-10424` is on QC hold, and its internal MFI re-test note is filtered out before the result reaches the model.

![Multi-tool chaining terminal run](docs/images/demo_chaining.png)

All 131 Python tests run locally in about 2 seconds with a scripted `FakeLLM` and a deterministic `FakeEmbedder` (28 from Week 1, 32 from Week 2, 19 from Week 3, 42 from Week 4 and the Web UI, and 10 added after real-world QA).

![Offline pytest suite](docs/images/demo_pytest.png)

### Week 2: multi-tool triage and manual review fixes

[Watch the Week 2 multi-tool triage terminal walkthrough (MP4)](docs/images/week2_walkthrough.mp4) showing multi-round tool chaining, CoA and claim-eligibility lookups, human escalation, and safety-cap verification.

Running `python -m ticketpilot --batch` across the 13 sample tickets:

- 12 of 13 tickets chained two or more tools (up to 4 tools on `T-003`: `classify_ticket_category` -> `lookup_order_status` -> `check_claim_eligibility` -> `lookup_lot_coa`).
- 2 of 13 tickets (15.4%) escalated to human teams: `T-011` (EU 10/2011 compliance) to Legal & Regulatory Compliance, and `T-012` (90-day credit terms and 8% rebate) to Account Management.
- Zero internal QC notes leaked on `SO-10424` / `L2611-0462` (`T-002` and `T-005`).
- `scripts/02_verify_safety_cap.py` confirmed that a deliberately confusing multi-account audit ticket stops at `max_steps=2`, logs `WARNING [ticketpilot.agent] Safety cap reached`, and returns a safe fallback reply.

![T-003 4-tool chain for claim eligibility and lot CoA](docs/images/week2_t003_claim_coa.png)

![T-012 customer lookup and human escalation](docs/images/week2_t012_escalation.png)

![T-002 multi-order triage with QC hold](docs/images/week2_t002_multi_order.png)

Manual review of the Week 2 batch caught three bugs that were fixed and covered by regression tests:

1. Misclassified shipping ticket (`T-008`). Asking whether a lot number was assigned on a dispatch-schedule inquiry (`SO-10422`) tied bare `"lot"` against `"dispatch"` (1 to 1) and fell into `quality`. Changing `"lot"` to `"lot coa"` and adding `"schedule"` fixed `T-008` to `shipping` (`high` confidence).
2. Skipped customer lookup on commercial escalation (`T-012`). Updating `SYSTEM_PROMPT` and the `lookup_customer` description made the agent chain `lookup_customer` -> `escalate_to_human` and name the assigned account manager (Sara Lim).
3. LaTeX in an email draft (`T-003`). Adding a plain-text email rule fixed `$\le$ 0.25%` to `<= 0.25%`.

### Week 3: policy RAG, embedding cache, and `top_k` sensitivity

Running `python -m ticketpilot --batch --delay 2.0 --show-chunks --out traces/triage_week3.json` ([triage_week3.json](traces/triage_week3.json)) across 15 tickets using `gemini-3.5-flash-lite` + `gemini-embedding-001` (3072 dimensions):

- 14 of 15 tickets called `search_policy_docs` before replying (`T-002` skipped retrieval appropriately).
- 13 of 15 replies included inline `[doc.txt#chunk-N]` citations and a `Policy Sources:` footer, with 0 phantom citations and 0 leaked internal notes.
- `scripts/03_verify_rag_cache.py` verified SHA-256 hash-keyed caching in `.cache/policy_embeddings.json`: pass 1 embedded all 15 chunks (`cache_misses=15`), and pass 2 hit the cache 15 of 15 times (`cache_misses=0`).
- `scripts/04_topk_sensitivity.py --live` compared `top_k=1` vs `top_k=3`: on `T-003`, `top_k=1` missed `refund_policy.txt#chunk-1` (the 30-day window) while `top_k=3` retrieved both refund chunks; on `T-004`, `refund_policy.txt#chunk-3` (`0.8028`) beat `refund_policy.txt#chunk-1` (`0.8025`) by `0.0003`.
- Also fixed a Gemini OpenAI-compatible batch-embedding quirk (`item.index` returning `None` in `llm.py`) and discouraged echoing tool names like `[lookup_order_status]` inside replies.

![Week 3 pytest, embedding cache reuse, and T-003 RAG tool trace](docs/images/week3_cache_and_rag_trace.png)

![T-003 policy-grounded reply with inline refund_policy.txt citations](docs/images/week3_t003_policy_citations.png)

![T-014 undocumented policy refusal and human escalation](docs/images/week3_t014_undocumented_policy.png)

### Week 4: FastAPI service, guardrails, evaluation fixes, and Web UI

[Watch the 45-second live Web UI walkthrough (MP4)](docs/images/week4_ui_demo.mp4) showing 5-tool claim + CoA + RAG triage (`SO-10423`), clickable policy citations, QC-hold privacy filtering (`SO-10424`), low-confidence guardrail auto-escalation, and the API & Settings drawer.

Reading the `eval_v1.json` transcripts by hand surfaced three failure patterns that were fixed before `eval_v2.json`:

1. Over-escalation on port-delay freight rebate (`E-006`): clarifying `SYSTEM_PROMPT` and `escalate_to_human` removed the false escalation (`Escalation Accuracy: 91.7% -> 100.0%`).
2. Escalating without searching policy first (`E-008`, `E-009`): requiring `search_policy_docs` before escalation lifted `Policy Retrieval Accuracy: 75.0% -> 100.0%`.
3. Tool name leaked into `Policy Sources:` (`E-003`) and unbacked `"I have escalated"` phrasing (`E-007`): fixed via `sanitize_draft_reply()` (tested in `tests/test_guardrails.py`) and stricter prompt rules.

`scripts/05_verify_api_and_guardrails.py` confirmed `GET /health`, `422` validation, 5-tool RAG triage on `SO-10423`, low-confidence guardrail escalation, 2-ticket `POST /triage/batch` (`19.9s` total), and JSONL audit entries in `logs/requests.jsonl`.

![TicketPilot Web UI showing low-confidence safety guardrail auto-escalation to Senior Support Desk](docs/images/week4_ui_guardrail.png)

</details>

---
*Built as part of the SkillMe AI Engineer virtual internship and extended into a domain-specific portfolio project. All companies, people, and data are fictional.*
