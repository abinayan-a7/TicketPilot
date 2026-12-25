# Deploying TicketPilot

TicketPilot serves its Web UI (`GET /`), Swagger API docs (`GET /docs/`), and API endpoints (`GET /health`, `GET /api/presets`, `POST /triage`, `POST /triage/batch`) with rate limiting, a shared daily live-request cap, Instant Demo Replay, and session-only BYOK (`X-LLM-API-Key`).

The live deployment runs on Cloudflare Workers at [ticketpilot.abi-builds.workers.dev](https://ticketpilot.abi-builds.workers.dev/).

## Option 1: Cloudflare Workers with Static Assets (free tier, no card required)

The `cloudflare-pages/` directory holds a self-contained Cloudflare Worker bundle generated from the Python source (`scripts/build_cf_pages.py`):

- `wrangler.jsonc` configures the Worker name (`ticketpilot`), `worker.js` entrypoint, and `./public` static assets (`ASSETS` binding).
- `worker.js` routes `/health`, `/api/presets`, `/triage`, and `/triage/batch` to the handlers in `functions/`, and falls back to `env.ASSETS` for the Web UI and Swagger `/docs/`.
- `functions/_lib/data.js` contains the pre-embedded `gemini-embedding-001` policy chunk vectors, synthetic datasets, presets, and `SYSTEM_PROMPT`.
- `functions/_lib/engine.js` is the JavaScript port of the agent loop, tools, and guardrails.

### Deploy via Cloudflare Workers Builds (Git integration)

1. Push your `main` branch to GitHub (`abinayan-a7/TicketPilot`).
2. Sign in to [dash.cloudflare.com](https://dash.cloudflare.com) and go to **Compute (Workers & Pages) -> Create -> Workers -> Import a repository**, then select `abinayan-a7/TicketPilot`.
3. Configure the build settings:
   - **Production branch:** `main`
   - **Root directory:** `cloudflare-pages`
   - **Build command:** *(leave empty)*
   - **Deploy command:** `npx wrangler deploy`
4. Under **Settings -> Variables and Secrets**, add:
   - `LLM_API_KEY` (Secret) = your Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
   - Optional overrides (defaults are set in `engine.js`):
     - `LLM_MODEL` = `gemini-3.5-flash-lite`
     - `TICKETPILOT_RATE_LIMIT_RPM` = `6`
     - `TICKETPILOT_DAILY_LIVE_LIMIT` = `100`
     - `TICKETPILOT_MAX_BATCH_SIZE` = `3`
5. Save and deploy. Your endpoints are live at:
   - Web UI: `https://<worker-name>.<subdomain>.workers.dev/`
   - Swagger API docs: `https://<worker-name>.<subdomain>.workers.dev/docs/`
   - Health and quota status: `https://<worker-name>.<subdomain>.workers.dev/health`

### Keeping the Cloudflare bundle in sync

Whenever you edit `src/ticketpilot/static/*`, policy docs, synthetic JSON data, `SYSTEM_PROMPT`, or `demo_presets.py`, regenerate the bundle and run the Worker test suite:

```bash
python scripts/build_cf_pages.py
node --test tests/test_cf_pages.mjs
```

If you change tool or guardrail logic in Python (`tools.py`, `guardrails.py`, `agent.py`), mirror the change in `cloudflare-pages/functions/_lib/engine.js` as well.

### Troubleshooting: "This project is disconnected from your Git account"

If Cloudflare stops triggering builds on pushes to `main` and shows a disconnected Git banner under **Settings -> Build**:

1. In GitHub, go to **Settings -> Applications -> Installed GitHub Apps -> Cloudflare Workers & Pages -> Configure** and verify that `abinayan-a7/TicketPilot` is included under **Repository access**.
2. In Cloudflare **Workers & Pages -> ticketpilot -> Settings -> Build**, click **Disconnect** next to the Git repository to clear the stale webhook.
3. Click **Connect**, re-select `abinayan-a7/TicketPilot`, confirm Production branch `main`, Root directory `cloudflare-pages`, and Deploy command `npx wrangler deploy`, then save. Your encrypted `LLM_API_KEY` secret stays intact.

## Option 2: Render Web Service (runs Python FastAPI directly)

A [`render.yaml`](../render.yaml) Blueprint is included, or create a Python 3 Web Service manually:

- **Build command:** `pip install .`
- **Start command:** `uvicorn ticketpilot.api:app --host 0.0.0.0 --port $PORT`
- **Environment variables:** `LLM_API_KEY`, `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `LLM_MODEL=gemini-3.5-flash-lite`, `TICKETPILOT_RATE_LIMIT_RPM=6`, `TICKETPILOT_DAILY_LIVE_LIMIT=100`, `TICKETPILOT_MAX_BATCH_SIZE=3`.

## Option 3: Docker (local, Cloud Run, Fly.io, or Hugging Face Spaces)

A non-root (`UID 1000`) [`Dockerfile`](../Dockerfile) is included and honors `$PORT` (default `7860`):

```bash
docker build -t ticketpilot .
docker run --rm -p 7860:7860 -e LLM_API_KEY="your-key-here" ticketpilot
```
