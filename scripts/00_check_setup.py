"""Step 0: check that .env is set up and your Gemini key works.

    python scripts/00_check_setup.py

Run it once with LLM_MODEL empty to see which models your key can use,
then set LLM_MODEL in .env and run it again.
"""
import os
import sys

from dotenv import load_dotenv
from openai import APIError, OpenAI

load_dotenv()
key = os.getenv("LLM_API_KEY", "")
base_url = os.getenv("LLM_BASE_URL", "")
model = os.getenv("LLM_MODEL", "")

if not key or key == "your-gemini-key-here":
    sys.exit("✗ LLM_API_KEY is missing. Did you run `cp .env.example .env` and paste your key into .env?")
if not base_url:
    sys.exit("✗ LLM_BASE_URL is missing. Copy it from .env.example.")
print(f"✓ API key loaded ({len(key)} characters; never printed)")

client = OpenAI(api_key=key, base_url=base_url)

try:
    names = sorted(m.id.removeprefix("models/") for m in client.models.list() if "gemini" in m.id)
except APIError as e:
    sys.exit(f"✗ The API rejected the request: {e}\n  Check that the key is correct and active in AI Studio.")

print(f"✓ Key works. {len(names)} Gemini models available:")
for name in names:
    print("   ", name)

if not model:
    sys.exit("\n→ Choose a recent 'flash' model from the list, put it in LLM_MODEL in .env, and run this again.")

try:
    reply = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": "Reply with exactly: setup ok"}]
    )
except APIError as e:
    sys.exit(f"✗ Model '{model}' failed: {e}")
print(f"\n✓ {model} replied: {reply.choices[0].message.content!r}")

embed_model = os.getenv("LLM_EMBEDDING_MODEL") or "gemini-embedding-001"
try:
    emb = client.embeddings.create(model=embed_model, input=["Meridian Polymers refund policy check"])
except APIError as e:
    sys.exit(f"✗ Embedding model '{embed_model}' failed: {e}")
dims = len(emb.data[0].embedding)
print(f"✓ Embedding model '{embed_model}' works ({dims} dimensions)")

