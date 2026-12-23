# Hugging Face Spaces (Docker) image for TicketPilot API + Built-in Web UI
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/ \
    LLM_MODEL=gemini-3.5-flash-lite \
    LLM_EMBEDDING_MODEL=gemini-embedding-001 \
    TICKETPILOT_RATE_LIMIT_RPM=6 \
    TICKETPILOT_DAILY_LIVE_LIMIT=100 \
    TICKETPILOT_MAX_BATCH_SIZE=3 \
    TICKETPILOT_REQUEST_LOG=/tmp/ticketpilot_logs/requests.jsonl

# Hugging Face Spaces requires running as non-root UID 1000.
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user:user pyproject.toml README.md ./
COPY --chown=user:user src/ ./src/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && mkdir -p /home/user/app/.cache /tmp/ticketpilot_logs \
    && chown -R user:user /home/user/app /tmp/ticketpilot_logs

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn ticketpilot.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
