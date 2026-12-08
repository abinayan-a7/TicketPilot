# TicketPilot: AI Support Desk for a Polymer Resin Supplier

> **Status:** Week 2 of 4: multi-tool triage agent that classifies incoming B2B resin support tickets, checks order status, claim eligibility, and lot Certificates of Analysis (CoA), and escalates legal or commercial requests to human teams.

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
| `src/ticketpilot/llm.py` | The only provider-specific code (Gemini via its OpenAI-compatible API, with `429` rate-limit backoff) |
| `src/ticketpilot/tools.py` | Six tool functions, Pydantic argument schemas, allowlist filters, and registry |
| `src/ticketpilot/agent.py` | Multi-round agent loop (`run_agent`), `triage_ticket` wrapper, system prompt, and step-limit warning |
| `src/ticketpilot/__main__.py` | CLI supporting both single-message queries and `--batch` ticket triage runs |
| `src/ticketpilot/data/` | Fictional B2B resin orders, customer accounts, lot CoAs (`coa.json`), and 13 sample tickets (`tickets.json`) |
| `scripts/01_first_tool_call.py` | Minimal standalone example showing one tool call without package abstractions |
| `scripts/02_verify_safety_cap.py` | Verifies the `max_steps` safety cap stops a deliberately confusing multi-hop ticket and logs a warning |
| `tests/` | Offline pytest suite (60 tests) driven by a scripted fake LLM (no API key needed) |

### Toolset

| Tool | Added | Purpose |
|---|---|---|
| `lookup_order_status(order_id)` | Week 1 | Order status, grade, lot number, carrier, tracking, and ETA (strips `internal_note`) |
| `lookup_customer(email)` | Week 1 | Company profile, account tier, account manager, and order IDs |
| `classify_ticket_category(text)` | Week 2 | Keyword-based routing into `shipping`, `quality`, `billing`, or `other` with confidence score |
| `check_claim_eligibility(order_id)` | Week 2 | Checks delivery status and Meridian Polymers' 30-day post-delivery claim window |
| `lookup_lot_coa(lot_no)` | Week 2 | Released CoA lab values (MFI, IV, moisture, density, Izod, HDT); hides `internal_lab_note` on QC-held lots |
| `escalate_to_human(reason, priority, order_id)` | Week 2 | Hands off legal/regulatory, commercial, or uncertain tickets to the right specialist team |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env              # add your Gemini API key and model name
python scripts/00_check_setup.py  # verifies your key and lists available models
python -m ticketpilot "Hi, where is our order SO-10421?" --raw
python -m ticketpilot --batch --delay 2.5 --out traces/triage_report.json
python -m ticketpilot --batch --ticket T-003
python scripts/02_verify_safety_cap.py
pytest -v                         # 60 offline tests, no API key needed
```

`--raw` prints every raw API response so you can see the model's `tool_calls` request before the final answer. `--batch` triages every ticket in `src/ticketpilot/data/tickets.json` and prints each ticket's category, tools called, escalation status, drafted reply, and a batch summary.

## Example runs

[Watch the 41-second end-to-end terminal walkthrough (MP4)](docs/images/demo_walkthrough.mp4) showing `pytest -v`, a live `--raw` tool call for `SO-10421`, and multi-tool chaining in one session.

### Multi-tool chaining (`lookup_customer` to `lookup_order_status`)

When a customer provides only their email (`procurement@blowpack.example`), the agent chains `lookup_customer` to find their order IDs (`SO-10421`, `SO-10424`), then calls `lookup_order_status` for each order. For `SO-10424` (on QC hold), the internal MFI re-test note is filtered out before the result reaches the model.

![Multi-tool chaining terminal run](docs/images/demo_chaining.png)

### Offline test suite

All 60 tests (28 from Week 1 plus 32 added in Week 2) run locally in under a second using a scripted `FakeLLM`, covering order and lot ID normalisation, internal-field filtering on both orders and CoAs, keyword classification, 30-day claim eligibility rules, escalation routing, malformed tool arguments, unknown tools, runaway-loop step limits with warning logging, and multi-tool chaining.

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

## Design decisions

I designed the tools to return errors as structured results instead of raising exceptions. That puts the error into the model's context window so it can fix its arguments on the next turn, or explain the problem plainly to the customer when it cannot recover.

Sensitive internal fields (such as `internal_note` on orders and `internal_lab_note` on lot CoAs) are filtered out inside the tool code via explicit allowlists (`CUSTOMER_VISIBLE_FIELDS` and `COA_VISIBLE_FIELDS`) instead of relying on prompt instructions. That gives hard protection against prompt injection, jailbreaking, or the model overlooking a rule, and dropping unused fields also cuts token usage.

Order IDs and lot numbers are normalised in code (`so10424`, `so 10424`, `SO-10424` all map to `SO-10424`; `l2611 0457` maps to `L2611-0457`). Customers type IDs in many formats, so handling normalisation in Python keeps inputs consistent for downstream lookups without stuffing strict formatting rules into the tool description.

The agent loop enforces a `max_steps` limit and logs a structured warning (`logging.warning` plus a tracer `warning` event) whenever it triggers. If the model gets stuck on an error or repeats tool calls on a confusing ticket, the loop stops safely and protects against runaway API costs.

`check_claim_eligibility` evaluates the 30-day post-delivery claim window against a configurable reference date (defaulting to the dataset's `2026-12-03` anchor) so claim-window tests and demos stay deterministic over time instead of rotting as the calendar moves forward.

All provider-specific SDK code lives in `src/ticketpilot/llm.py` behind an OpenAI-compatible client (with automatic `429` rate-limit backoff for batch runs on free-tier keys), so switching from Gemini to another provider (such as Groq) only requires changing `.env`.

## Known limitations

All order, customer, CoA, and ticket records are synthetic JSON files, there is no authentication (anyone can query any order ID or email), conversations are single-turn CLI runs, category classification uses simple keyword rules (intentionally kept simple for Week 2), claim rules are hardcoded in tool code rather than retrieved from policy documents (coming in Week 3), and the live loop has only been tested against Gemini so far.

## Roadmap

- [x] Week 1: tool-calling loop, order and customer lookup, multi-tool chaining, offline tests
- [x] Week 2: multi-tool triage agent (classification, claim eligibility, lot CoA check, human escalation, batch runner, safety cap)
- [ ] Week 3: RAG over policies and technical datasheets, with citations
- [ ] Week 4: FastAPI endpoint, evals, guardrails, live demo

---
*Built as part of the SkillMe AI Engineer virtual internship and extended into a domain-specific portfolio project. All companies, people, and data are fictional.*
