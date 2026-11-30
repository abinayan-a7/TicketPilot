# TicketPilot: AI Support Desk for a Polymer Resin Supplier

> **Status:** Week 1 of 4: tool-calling agent that looks up B2B resin orders and customer accounts.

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
| `src/ticketpilot/llm.py` | The only provider-specific code (Gemini via its OpenAI-compatible API) |
| `src/ticketpilot/tools.py` | Tool functions (`lookup_order_status`, `lookup_customer`), Pydantic schemas, and registry |
| `src/ticketpilot/agent.py` | The agent loop: system prompt, safe tool execution, and step limit |
| `src/ticketpilot/data/` | Fictional B2B resin orders and customer accounts |
| `scripts/01_first_tool_call.py` | Minimal standalone example showing one tool call without package abstractions |
| `tests/` | Offline pytest suite driven by a scripted fake LLM (no API key needed) |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env              # add your Gemini API key and model name
python scripts/00_check_setup.py  # verifies your key and lists available models
python -m ticketpilot "Hi, where is our order SO-10421?" --raw
pytest -v                         # 28 offline tests, no API key needed
```

`--raw` prints every raw API response so you can see the model's `tool_calls` request before the final answer.

## Example runs

[Watch the 41-second end-to-end terminal walkthrough (MP4)](docs/images/demo_walkthrough.mp4) showing `pytest -v`, a live `--raw` tool call for `SO-10421`, and multi-tool chaining in one session.

### Multi-tool chaining (`lookup_customer` to `lookup_order_status`)

When a customer provides only their email (`procurement@blowpack.example`), the agent chains `lookup_customer` to find their order IDs (`SO-10421`, `SO-10424`), then calls `lookup_order_status` for each order. For `SO-10424` (on QC hold), the internal MFI re-test note is filtered out before the result reaches the model.

![Multi-tool chaining terminal run](docs/images/demo_chaining.png)

### Offline test suite

All 28 tests run locally in under a second using a scripted `FakeLLM`, covering ID normalisation, internal-field filtering, malformed tool arguments, unknown tools, runaway-loop step limits, and multi-tool chaining.

![Offline pytest suite](docs/images/demo_pytest.png)

## Design decisions

I designed the tools to return errors as structured results instead of raising exceptions. That puts the error into the model's context window so it can fix its arguments on the next turn, or explain the problem plainly to the customer when it cannot recover.

Sensitive internal fields (such as `internal_note`) are filtered out inside the tool code instead of relying on prompt instructions. That gives hard protection against prompt injection, jailbreaking, or the model overlooking a rule, and dropping unused fields also cuts token usage.

Order IDs are normalised in code (`so10424`, `so 10424`, `SO-10424` all map to `SO-10424`). Customers type IDs in many formats, so handling normalisation in Python keeps inputs consistent for downstream lookups without stuffing strict formatting rules into the tool description.

The agent loop enforces a `max_steps` limit. If the model gets stuck on an error or repeats the same tool call, the loop stops safely and protects against runaway API costs.

All provider-specific SDK code lives in `src/ticketpilot/llm.py` behind an OpenAI-compatible client, so switching from Gemini to another provider (such as Groq) only requires changing `.env`.

## Known limitations

All order and customer records are synthetic JSON files, there is no authentication (anyone can query any order ID or email), conversations are single-turn CLI runs, and the live loop has only been tested against Gemini so far.

## Roadmap

- [x] Week 1: tool-calling loop, order and customer lookup, multi-tool chaining, offline tests
- [ ] Week 2: multi-tool triage agent (classification, claim eligibility, lot CoA check)
- [ ] Week 3: RAG over policies and technical datasheets, with citations
- [ ] Week 4: FastAPI endpoint, evals, guardrails, live demo

---
*Built as part of the SkillMe AI Engineer virtual internship and extended into a domain-specific portfolio project. All companies, people, and data are fictional.*
