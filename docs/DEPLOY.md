# Deploying TicketPilot Publicly (Web UI + API)

TicketPilot serves its customer-facing Web UI (`GET /`), Swagger API docs (`GET /docs`), and endpoints (`GET /health`, `GET /api/presets`, `POST /triage`, `POST /triage/batch`) with built-in public quota safeguards, Instant Demo Replay, and session-only BYOK (`X-LLM-API-Key`).

---

## Option 1: Cloudflare Pages (Recommended · \$0 / No Credit Card / Zero Cold Starts)

The `cloudflare-pages/` directory is a self-contained, zero-build Cloudflare Pages bundle generated directly from your Python source of truth (`scripts/build_cf_pages.py`), with pre-computed `gemini-embedding-001` policy chunk vectors and ES-module Pages Functions (`cloudflare-pages/functions/`).

### Deploy in 2 Minutes via Cloudflare Dashboard
1. Push your `main` branch to GitHub (`abinayan-a7/TicketPilot`).
2. Sign in to [dash.cloudflare.com](https://dash.cloudflare.com) (no credit card needed for Cloudflare Pages Free).
3. Go to **Workers & Pages → Create → Pages → Import an existing Git repository** and select **`abinayan-a7/TicketPilot`**.
4. Configure build settings:
   - **Production branch:** `main`
   - **Framework preset:** `None`
   - **Build command:** *(leave empty)*
   - **Build output directory:** `public`
   - **Root directory (advanced):** `cloudflare-pages`
5. Under **Environment variables (Production)**, add:
   - **`LLM_API_KEY`** = *(your Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)) — click **Encrypt**!*
   - *(Optional overrides — sensible defaults are already built into `engine.js`)*:
     - `LLM_MODEL` = `gemini-3.5-flash-lite`
     - `TICKETPILOT_RATE_LIMIT_RPM` = `6`
     - `TICKETPILOT_DAILY_LIVE_LIMIT` = `100`
     - `TICKETPILOT_MAX_BATCH_SIZE` = `3`
6. Click **Save and Deploy**.

Your live site is ready immediately at `https://<project-name>.pages.dev/`:
- **Customer Support UI:** `https://<project-name>.pages.dev/`
- **Swagger API Docs:** `https://<project-name>.pages.dev/docs`
- **Health & Quota JSON:** `https://<project-name>.pages.dev/health`

### Keeping `cloudflare-pages/` in Sync After Python Changes
Whenever you edit `src/ticketpilot/static/*`, policy docs, synthetic JSON data, or `demo_presets.py`, run:
```bash
python scripts/build_cf_pages.py
node --test tests/test_cf_pages.mjs
```

---

## Option 2: Render Web Service (Runs Python FastAPI Directly)

A [`render.yaml`](../render.yaml) Blueprint is included, or create a Python 3 Web Service manually:
- **Build Command:** `pip install .`
- **Start Command:** `uvicorn ticketpilot.api:app --host 0.0.0.0 --port $PORT`
- **Environment Variables:** `LLM_API_KEY`, `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `LLM_MODEL=gemini-3.5-flash-lite`, `TICKETPILOT_RATE_LIMIT_RPM=6`, `TICKETPILOT_DAILY_LIVE_LIMIT=100`, `TICKETPILOT_MAX_BATCH_SIZE=3`.

---

## Option 3: Docker (Local, Cloud Run, Fly.io, or Hugging Face Spaces PRO)

A non-root (`UID 1000`) [`Dockerfile`](../Dockerfile) is included and honors `$PORT` (default `7860`):

```bash
docker build -t ticketpilot .
docker run --rm -p 7860:7860 -e LLM_API_KEY="your-key-here" ticketpilot
```
