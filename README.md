# TicketPilot: AI Support Desk for a Polymer Resin Supplier

> **Status:** Week 1 of 4: tool-calling agent that looks up B2B resin orders.

<!-- ✍️ YOUR WORDS: a 1-2 sentence pitch. Who is this for, and what does it do?
     Later: add a demo GIF or screenshot right here, since it's the first thing recruiters look at. -->

## Why this project

<!-- ✍️ YOUR WORDS (3-5 sentences): Why a polymer supplier? What do support teams at resin
     suppliers actually deal with (order chasing, CoA requests, off-spec complaints, claims)?
     This is where your polymer science + industrial management background shows. -->

## What is a tool call?

<!-- ✍️ YOUR WORDS (3-5 sentences, as if explaining to a classmate). Cover:
     - the model never runs code; it returns a structured *request* ("call lookup_order_status with order_id=SO-10421")
     - YOUR code validates and runs the function, then sends the result back
     - why that matters (grounding, safety, control) -->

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
| `src/ticketpilot/tools.py` | Tool functions + Pydantic-generated schemas + registry |
| `src/ticketpilot/agent.py` | The loop: system prompt, safe tool execution, step limit |
| `src/ticketpilot/data/` | Fictional orders and customers |
| `scripts/01_first_tool_call.py` | The bare minimum example: no package code, one tool call |
| `tests/` | Offline tests using a scripted fake LLM (no API key needed) |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env              # then add your Gemini key and model name
python scripts/00_check_setup.py  # checks your key, lists models
python -m ticketpilot "Where is our order SO-10421?" --raw
pytest                            # offline, no key needed
```

`--raw` prints every raw API response, so you can see the tool-call step before the final answer.

## Example runs

<!-- ✍️ Paste real terminal output: (1) known order, (2) unknown order, (3) QC-hold order, (4) a greeting (no tool). -->

## Design decisions

<!-- ✍️ YOUR WORDS. This is the section that separates a portfolio project from a tutorial. One short paragraph each:
- Why tool errors are returned as results instead of raised
- Why internal fields (internal_note) are filtered out inside the tool, not left to the prompt
- Why order IDs are normalised in code instead of trusting the model to format them
- Why there's a max-step limit
- Why all provider code sits in one file -->

## Known limitations

<!-- ✍️ Be honest: fictional data, no authentication (anyone can query any order), single-turn, one provider tested... -->

## Roadmap

- [ ] Week 1: tool-calling loop, order lookup, offline tests
- [ ] Week 2: multi-tool triage agent (classification, claim eligibility, lot CoA check)
- [ ] Week 3: RAG over policies and technical datasheets, with citations
- [ ] Week 4: FastAPI endpoint, evals, guardrails, live demo

---
*Built as part of the SkillMe AI Engineer virtual internship, extended into a domain-specific portfolio project. All companies, people and data are fictional.*
