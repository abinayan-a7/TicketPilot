# Deploying TicketPilot (Web UI + FastAPI) on Hugging Face Spaces

TicketPilot ships with a built-in single-page Web UI (`GET /`), interactive Swagger docs (`GET /docs`), and public quota protections (`Dockerfile`) ready for a free **Hugging Face Docker Space** (2 vCPU, 16 GB RAM, 48-hour idle timeout, HTTPS URL).

## 1. Create the Docker Space

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Name the Space (e.g. `ticketpilot`).
3. Select **Docker** as the Space SDK and choose **Blank** template.
4. Select **CPU basic · 2 vCPU · 16 GB** (Free) and set visibility to **Public**.

## 2. Configure Secrets & Variables (Space Settings)

In your Space's **Settings → Variables and secrets**:

- **Secret** (encrypted, never exposed):
  - `LLM_API_KEY`: your Gemini API key from Google AI Studio (`https://aistudio.google.com/apikey`).
- **Variables** (optional — sensible defaults are already baked into `Dockerfile`):
  - `LLM_MODEL`: e.g. `gemini-2.5-flash-lite` or `gemini-3.5-flash-lite` (match a model your key supports)
  - `LLM_EMBEDDING_MODEL`: `gemini-embedding-001`
  - `TICKETPILOT_RATE_LIMIT_RPM`: `6` (per-IP requests/min)
  - `TICKETPILOT_DAILY_LIVE_LIMIT`: `100` (shared daily live cap across all visitors; BYOK requests bypass this)
  - `TICKETPILOT_MAX_BATCH_SIZE`: `3` (caps `/triage/batch` on public deploys)

> Note: Even if `LLM_API_KEY` is omitted or your free-tier quota is temporarily exhausted, visitors can still test all 6 sample tickets via **Instant Demo Replay** or enter their own session-only Gemini key in the **BYOK** drawer (`X-LLM-API-Key` header, never stored or logged).

## 3. Add Hugging Face Space YAML Frontmatter & Push

Hugging Face Spaces expects a short YAML header at the top of the Space repo's `README.md`:

```yaml
---
title: TicketPilot
emoji: 🧪
colorFrom: teal
colorTo: blue
sdk: docker
app_port: 7860
---
```

Push the `ticketpilot/` directory to your Space git remote:

```bash
git remote add hf https://huggingface.co/spaces/<your-hf-username>/ticketpilot
git push hf week-4:main
```

*(If pushing from a monorepo root, push only `ticketpilot/` via `git subtree push --prefix=ticketpilot hf main` or push directly from inside `ticketpilot/`, which is already its own git repository.)*

## 4. Verify the Live Public Space

Once the Docker build finishes (usually 1–2 minutes):

- **Interactive Web UI**: `https://<your-hf-username>-ticketpilot.hf.space/`
- **Swagger API Docs**: `https://<your-hf-username>-ticketpilot.hf.space/docs`
- **Health & Quota JSON**: `https://<your-hf-username>-ticketpilot.hf.space/health`
- **Direct API call**:
  ```bash
  curl -s -X POST "https://<your-hf-username>-ticketpilot.hf.space/triage" \
    -H "Content-Type: application/json" \
    -d '{"order_id":"SO-10421","subject":"ETA check","body":"Where is order SO-10421?"}'
  ```
