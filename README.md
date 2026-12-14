# TicketPilot: AI Support Desk for a Polymer Resin Supplier

> **Status:** Week 3 of 4: multi-tool triage agent with policy & technical datasheet RAG (`search_policy_docs`), hash-keyed embedding caching, inline chunk citations, and honest `"cannot confirm"` refusals for undocumented policies.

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
| `src/ticketpilot/agent.py` | Multi-round agent loop (`run_agent`), `triage_ticket` wrapper with citation extraction, system prompt, and step-limit warning |
| `src/ticketpilot/__main__.py` | CLI supporting single-message queries and `--batch` triage runs (with `--show-chunks` retrieval inspection) |
| `src/ticketpilot/data/` | Fictional B2B resin orders, customer accounts, lot CoAs (`coa.json`), 15 sample tickets (`tickets.json`), and 5 policy/datasheet docs (`policies/*.txt`) |
| `scripts/01_first_tool_call.py` | Minimal standalone example showing one tool call without package abstractions |
| `scripts/02_verify_safety_cap.py` | Verifies the `max_steps` safety cap stops a deliberately confusing multi-hop ticket and logs a warning |
| `scripts/03_verify_rag_cache.py` | Verifies hash-keyed embedding cache reuse (0 document re-embeddings on re-run), refund citations, and `"cannot confirm"` refusal on undocumented policy |
| `scripts/04_topk_sensitivity.py` | Stretch goal: compares `top_k=1` vs `top_k=3` retrieved chunks and live replies on 3 multi-policy tickets |
| `tests/` | Offline pytest suite (79 tests) driven by scripted `FakeLLM` and deterministic `FakeEmbedder` (no API key needed) |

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
python -m ticketpilot "Hi, where is our order SO-10421?" --raw
python -m ticketpilot --batch --delay 2.0 --show-chunks --out traces/triage_week3.json
python -m ticketpilot --batch --ticket T-003 --show-chunks
python scripts/02_verify_safety_cap.py
python scripts/03_verify_rag_cache.py
python scripts/04_topk_sensitivity.py --live --delay 2.0
pytest -v                         # 79 offline tests, no API key needed
```

`--raw` prints every raw API response so you can see the model's `tool_calls` request before the final answer. `--batch` triages every ticket in `src/ticketpilot/data/tickets.json` and prints each ticket's category, tools called, retrieved and cited policy chunks (`--show-chunks` also prints chunk excerpts), escalation status, drafted reply, and a batch summary.

## Example runs

[Watch the 41-second end-to-end terminal walkthrough (MP4)](docs/images/demo_walkthrough.mp4) showing `pytest -v`, a live `--raw` tool call for `SO-10421`, and multi-tool chaining in one session.

### Multi-tool chaining (`lookup_customer` to `lookup_order_status`)

When a customer provides only their email (`procurement@blowpack.example`), the agent chains `lookup_customer` to find their order IDs (`SO-10421`, `SO-10424`), then calls `lookup_order_status` for each order. For `SO-10424` (on QC hold), the internal MFI re-test note is filtered out before the result reaches the model.

![Multi-tool chaining terminal run](docs/images/demo_chaining.png)

### Offline test suite

All 79 tests (28 from Week 1, 32 from Week 2, plus 19 added in Week 3) run locally in under a second using a scripted `FakeLLM` and deterministic `FakeEmbedder`, covering order and lot ID normalisation, internal-field filtering on both orders and CoAs, keyword classification, 30-day claim eligibility rules, escalation routing, section-aware chunking, cosine similarity, SHA-256 embedding cache reuse and single-chunk invalidation, real policy corpus ranking, citation extraction, missing-policy refusals, malformed tool arguments, unknown tools, runaway-loop step limits, and multi-tool chaining.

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

## Design decisions

I designed the tools to return errors as structured results instead of raising exceptions. That puts the error into the model's context window so it can fix its arguments on the next turn, or explain the problem plainly to the customer when it cannot recover.

Sensitive internal fields (such as `internal_note` on orders and `internal_lab_note` on lot CoAs) are filtered out inside the tool code via explicit allowlists (`CUSTOMER_VISIBLE_FIELDS` and `COA_VISIBLE_FIELDS`) instead of relying on prompt instructions. That gives hard protection against prompt injection, jailbreaking, or the model overlooking a rule, and dropping unused fields also cuts token usage.

Order IDs and lot numbers are normalised in code (`so10424`, `so 10424`, `SO-10424` all map to `SO-10424`; `l2611 0457` maps to `L2611-0457`). Customers type IDs in many formats, so handling normalisation in Python keeps inputs consistent for downstream lookups without stuffing strict formatting rules into the tool description.

The agent loop enforces a `max_steps` limit and logs a structured warning (`logging.warning` plus a tracer `warning` event) whenever it triggers. If the model gets stuck on an error or repeats tool calls on a confusing ticket, the loop stops safely and protects against runaway API costs.

`check_claim_eligibility` evaluates the 30-day post-delivery claim window against a configurable reference date (defaulting to the dataset's `2026-12-03` anchor) so claim-window tests and demos stay deterministic over time instead of rotting as the calendar moves forward.

All provider-specific SDK code lives in `src/ticketpilot/llm.py` behind an OpenAI-compatible client (with automatic `429` rate-limit backoff for batch runs on free-tier keys), so switching from Gemini to another provider (such as Groq) only requires changing `.env`.

## Known limitations

All order, customer, CoA, policy, and ticket records are synthetic local files, there is no authentication (anyone can query any order ID or email), conversations are single-turn CLI runs, category classification uses simple keyword rules, `check_claim_eligibility` still computes the 30-day date arithmetic in code alongside retrieved policy rules, small prompt-formatting leaks (like occasional bracketed tool names) are mitigated via prompt instructions rather than output guardrails (coming in Week 4), and the live loop has only been tested against Gemini so far.

## Roadmap

- [x] Week 1: tool-calling loop, order and customer lookup, multi-tool chaining, offline tests
- [x] Week 2: multi-tool triage agent (classification, claim eligibility, lot CoA check, human escalation, batch runner, safety cap)
- [x] Week 3: RAG over policies and technical datasheets (`search_policy_docs`), hash-keyed embedding cache, inline citations, missing-policy refusal, and `top_k` sensitivity comparison
- [ ] Week 4: FastAPI endpoint, evals, guardrails, live demo

---
*Built as part of the SkillMe AI Engineer virtual internship and extended into a domain-specific portfolio project. All companies, people, and data are fictional.*
