# Deploying TicketPilot Publicly (Web UI + FastAPI)

TicketPilot serves its customer-facing Web UI (`GET /`), interactive Swagger docs (`GET /docs`), and FastAPI endpoints (`POST /triage`, `POST /triage/batch`) from a single Python process with built-in public quota safeguards.

---

## Option 1: Render Free Web Service (Recommended · \$0 / No Credit Card)

A [`render.yaml`](../render.yaml) Blueprint is included at the repository root.

### One-Click Blueprint Deploy
1. Push your branch (`week-4` or `main`) to GitHub (`abinayan-a7/TicketPilot`).
2. Sign in to [dashboard.render.com](https://dashboard.render.com) with GitHub.
3. Click **New + → Blueprint** and select your `TicketPilot` repository.
4. Render reads `render.yaml` automatically and prompts you for **`LLM_API_KEY`** (paste your Gemini key from [Google AI Studio](https://aistudio.google.com/apikey)).
5. Click **Apply** — Render builds (`pip install .`) and launches `uvicorn ticketpilot.api:app --host 0.0.0.0 --port $PORT`.

### Manual Web Service Setup (Alternative)
If you prefer creating a Web Service manually (**New + → Web Service**):
- **Runtime:** Python 3
- **Build Command:** `pip install .`
- **Start Command:** `uvicorn ticketpilot.api:app --host 0.0.0.0 --port $PORT`
- **Instance Type:** Free
- **Health Check Path:** `/health`
- **Environment Variables:**
  - `LLM_API_KEY` = *(your Gemini API key)*
  - `LLM_BASE_URL` = `https://generativelanguage.googleapis.com/v1beta/openai/`
  - `LLM_MODEL` = `gemini-3.5-flash-lite`
  - `LLM_EMBEDDING_MODEL` = `gemini-embedding-001`
  - `TICKETPILOT_RATE_LIMIT_RPM` = `6`
  - `TICKETPILOT_DAILY_LIVE_LIMIT` = `100`
  - `TICKETPILOT_MAX_BATCH_SIZE` = `3`
  - `TICKETPILOT_REQUEST_LOG` = `/tmp/ticketpilot_logs/requests.jsonl`

> **Free-tier notes:** Render free services spin down after 15 minutes of inactivity (~45s wake-up on the first visit, then instant). Even if your shared daily Gemini cap is reached, visitors can still test all 6 sample tickets via **Instant Demo Replay** or paste their own session-only key in **Settings → BYOK** (`X-LLM-API-Key` header, never stored or logged).

### Verify Your Live URL
- **Customer Support UI:** `https://<your-service>.onrender.com/`
- **Swagger API Docs:** `https://<your-service>.onrender.com/docs`
- **Health & Quota JSON:** `https://<your-service>.onrender.com/health`
- **Direct API test:**
  ```bash
  curl -s -X POST "https://<your-service>.onrender.com/triage" \
    -H "Content-Type: application/json" \
    -d '{"order_id":"SO-10421","subject":"ETA check","body":"Where is order SO-10421?"}'
  ```

---

## Option 2: Docker (Local, Cloud Run, Fly.io, or Hugging Face Spaces PRO)

A non-root (`UID 1000`) [`Dockerfile`](../Dockerfile) is also included and honors `$PORT` (defaulting to `7860`):

```bash
docker build -t ticketpilot .
docker run --rm -p 7860:7860 -e LLM_API_KEY="your-key-here" ticketpilot
```

> Note: Hugging Face Spaces requires a paid **PRO** account to run Docker Spaces; use **Option 1 (Render Free)** for zero-cost public hosting.
