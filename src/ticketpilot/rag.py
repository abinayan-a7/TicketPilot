"""Lightweight policy RAG engine: section-aware chunking, hash-keyed JSON embedding cache, and cosine search.

Zero extra runtime dependencies: uses pure-Python cosine similarity and an injected `Embedder`
protocol (implemented by `OpenAICompatEmbedder` in llm.py for live runs, or `FakeEmbedder` in tests).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

DEFAULT_POLICIES_DIR = Path(__file__).parent / "data" / "policies"
DEFAULT_CACHE_PATH = Path(".cache") / "policy_embeddings.json"


class Embedder(Protocol):
    """Anything with a `model` name and `embed(texts)` method can power `PolicyIndex`."""

    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    source: str
    section: str
    text: str
    text_hash: str


@dataclass(frozen=True)
class IndexStats:
    total_chunks: int
    cache_hits: int
    cache_misses: int
    model: str
    cache_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_chunks": self.total_chunks,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "model": self.model,
            "cache_path": self.cache_path,
        }


def _word_count(text: str) -> int:
    return len(text.split())


def _is_section_heading(block: str) -> bool:
    first_line = block.lstrip().splitlines()[0] if block.strip() else ""
    return bool(re.match(r"^#{1,6}\s+", first_line))


def _split_long_block(block: str, max_words: int, overlap_words: int) -> list[str]:
    words = block.split()
    if len(words) <= max_words:
        return [block.strip()]

    step = max(1, max_words - max(0, min(overlap_words, max_words - 1)))
    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return pieces


def chunk_text(text: str, max_words: int = 250, overlap_words: int = 40) -> list[str]:
    """Split a policy document into focused, self-contained chunks.

    Preserves `## ` section boundaries and blank-line paragraphs up to `max_words`.
    Falls back to an overlapping word window if any single paragraph exceeds `max_words`.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    cleaned = text.strip()
    if not cleaned:
        return []

    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", cleaned) if b.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    def flush() -> None:
        nonlocal current, current_words
        if current:
            chunks.append("\n\n".join(current))
            current = []
            current_words = 0

    for block in raw_blocks:
        block_words = _word_count(block)
        is_heading = _is_section_heading(block)

        # Keep a short single-line document title attached to the first section instead of
        # emitting an orphan title chunk, then start a fresh chunk on every subsequent heading.
        only_doc_title = (
            len(current) == 1
            and not _is_section_heading(current[0])
            and "\n" not in current[0]
            and current_words <= 25
        )
        if is_heading and current and not only_doc_title:
            flush()

        if block_words > max_words:
            flush()
            chunks.extend(_split_long_block(block, max_words=max_words, overlap_words=overlap_words))
            continue

        if current and (current_words + block_words) > max_words:
            flush()

        current.append(block)
        current_words += block_words

    flush()
    return chunks


def extract_section_title(chunk: str) -> str:
    """Pull a readable section heading from a chunk (falling back to the first line)."""
    for line in chunk.splitlines():
        stripped = line.strip()
        if re.match(r"^#{1,6}\s+", stripped):
            return re.sub(r"^#{1,6}\s+", "", stripped).strip()
    for line in chunk.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:80]
    return "General"


def chunk_hash(text: str, model: str) -> str:
    """Stable SHA-256 key combining the embedding model name and exact chunk text."""
    payload = f"{model}\n{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Pure-Python cosine similarity in [-1.0, 1.0]; returns 0.0 for zero-norm vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} vs {len(b)}")
    if not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class PolicyIndex:
    """Loads policy `.txt` docs, caches chunk embeddings by SHA-256 hash, and runs cosine search."""

    def __init__(
        self,
        embedder: Embedder,
        policies_dir: str | Path | None = None,
        cache_path: str | Path | None = None,
        max_words: int = 250,
        overlap_words: int = 40,
    ):
        self.embedder = embedder
        self.policies_dir = Path(policies_dir) if policies_dir else DEFAULT_POLICIES_DIR
        self.cache_path = Path(cache_path) if cache_path else DEFAULT_CACHE_PATH
        self.max_words = max_words
        self.overlap_words = overlap_words

        self._chunks: list[PolicyChunk] = []
        self._vectors: dict[str, list[float]] = {}
        self._indexed = False
        self.last_stats: IndexStats | None = None

    def load_chunks(self) -> list[PolicyChunk]:
        """Read and chunk every `*.txt` document in `policies_dir` in deterministic order."""
        if not self.policies_dir.exists():
            return []
        chunks: list[PolicyChunk] = []
        for path in sorted(self.policies_dir.glob("*.txt")):
            raw_text = path.read_text(encoding="utf-8")
            for idx, piece in enumerate(
                chunk_text(raw_text, max_words=self.max_words, overlap_words=self.overlap_words),
                start=1,
            ):
                chunks.append(
                    PolicyChunk(
                        chunk_id=f"{path.name}#chunk-{idx}",
                        source=path.name,
                        section=extract_section_title(piece),
                        text=piece,
                        text_hash=chunk_hash(piece, self.embedder.model),
                    )
                )
        return chunks

    def _read_cache(self) -> dict[str, list[float]]:
        if not self.cache_path.exists():
            return {}
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        vectors = raw.get("vectors") if isinstance(raw, dict) else None
        if not isinstance(vectors, dict):
            return {}
        return {
            str(k): [float(v) for v in vec]
            for k, vec in vectors.items()
            if isinstance(vec, list) and vec
        }

    def _write_cache(self, vectors: dict[str, list[float]]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.embedder.model,
            "vectors": vectors,
        }
        tmp_path = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        tmp_path.replace(self.cache_path)

    def ensure_indexed(self, force_reload: bool = False) -> IndexStats:
        """Ensure all policy chunks have embeddings, reusing cached vectors whenever hashes match."""
        if self._indexed and not force_reload:
            return IndexStats(
                total_chunks=len(self._chunks),
                cache_hits=len(self._chunks),
                cache_misses=0,
                model=self.embedder.model,
                cache_path=str(self.cache_path),
            )

        chunks = self.load_chunks()
        cached_vectors = self._read_cache()

        missing_chunks = [c for c in chunks if c.text_hash not in cached_vectors]
        cache_hits = len(chunks) - len(missing_chunks)
        cache_misses = len(missing_chunks)

        if missing_chunks:
            new_embeddings = self.embedder.embed([c.text for c in missing_chunks])
            if len(new_embeddings) != len(missing_chunks):
                raise RuntimeError(
                    f"Embedder returned {len(new_embeddings)} vectors for {len(missing_chunks)} chunks"
                )
            for chunk, vec in zip(missing_chunks, new_embeddings):
                cached_vectors[chunk.text_hash] = vec
            self._write_cache(cached_vectors)

        self._chunks = chunks
        self._vectors = cached_vectors
        self._indexed = True
        self.last_stats = IndexStats(
            total_chunks=len(chunks),
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            model=self.embedder.model,
            cache_path=str(self.cache_path),
        )
        return self.last_stats

    def search(self, query: str, top_k: int = 3) -> dict[str, Any]:
        """Embed `query` and return the top-`top_k` policy chunks ranked by cosine similarity."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return {"query": cleaned_query, "top_k": top_k, "results": [], "error": "Query cannot be empty."}

        stats = self.ensure_indexed()
        if not self._chunks:
            return {
                "query": cleaned_query,
                "top_k": top_k,
                "results": [],
                "cache_stats": stats.to_dict(),
                "error": "No policy documents found.",
            }

        query_vec = self.embedder.embed([cleaned_query])[0]
        scored = [
            (cosine_similarity(query_vec, self._vectors[chunk.text_hash]), chunk)
            for chunk in self._chunks
        ]
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        top_matches = scored[: max(1, top_k)]

        return {
            "query": cleaned_query,
            "top_k": top_k,
            "results": [
                {
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "section": chunk.section,
                    "score": round(score, 4),
                    "text": chunk.text,
                }
                for score, chunk in top_matches
            ],
            "cache_stats": stats.to_dict(),
        }
