"""Offline tests for Week 3 policy RAG: chunking, cosine similarity, hash-keyed cache, and retrieval.

Run just these:  pytest tests/test_rag.py -v
"""
import json
import math

import pytest
from fakes import FakeEmbedder

from ticketpilot.rag import (
    DEFAULT_POLICIES_DIR,
    PolicyIndex,
    chunk_hash,
    chunk_text,
    cosine_similarity,
    extract_section_title,
)


# --- chunk_text ---------------------------------------------------------------
def test_chunk_text_splits_markdown_sections_without_orphan_title():
    doc = (
        "Meridian Polymers — Sample Policy\n\n"
        "## 1. First Rule\nAlpha beta gamma delta.\n\n"
        "## 2. Second Rule\nEpsilon zeta eta theta."
    )
    chunks = chunk_text(doc, max_words=200)
    assert len(chunks) == 2
    assert "Sample Policy" in chunks[0]
    assert "## 1. First Rule" in chunks[0]
    assert chunks[1].startswith("## 2. Second Rule")
    assert extract_section_title(chunks[0]) == "1. First Rule"
    assert extract_section_title(chunks[1]) == "2. Second Rule"


def test_chunk_text_splits_oversized_paragraph_with_overlap():
    long_para = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text(long_para, max_words=50, overlap_words=10)
    assert len(chunks) == 3
    assert all(len(c.split()) <= 50 for c in chunks)
    # Check overlap between chunk 0 and chunk 1
    assert set(chunks[0].split()[-10:]) == set(chunks[1].split()[:10])


def test_chunk_text_empty_and_invalid_max_words():
    assert chunk_text("   \n\n  ") == []
    with pytest.raises(ValueError):
        chunk_text("hello", max_words=0)


# --- cosine_similarity --------------------------------------------------------
def test_cosine_similarity_properties():
    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
    assert math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([], []) == 0.0


def test_cosine_similarity_raises_on_dimension_mismatch():
    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])


# --- PolicyIndex caching ------------------------------------------------------
def test_policy_index_caches_embeddings_by_chunk_hash(tmp_path):
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    (policies_dir / "refund_policy.txt").write_text(
        "Title\n\n## 1. Window\n30-day post-delivery claim window.\n\n## 2. Samples\nRetain 2 kg resin sample.",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache" / "embeddings.json"

    embedder_1 = FakeEmbedder(model="fake-v1")
    idx_1 = PolicyIndex(embedder=embedder_1, policies_dir=policies_dir, cache_path=cache_path)
    stats_1 = idx_1.ensure_indexed()

    assert stats_1.total_chunks == 2
    assert stats_1.cache_hits == 0
    assert stats_1.cache_misses == 2
    assert embedder_1.embed_calls == 1
    assert cache_path.exists()

    cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
    assert cache_data["model"] == "fake-v1"
    assert len(cache_data["vectors"]) == 2

    # Second run with a brand-new PolicyIndex instance must reuse the cache with ZERO embed calls
    embedder_2 = FakeEmbedder(model="fake-v1")
    idx_2 = PolicyIndex(embedder=embedder_2, policies_dir=policies_dir, cache_path=cache_path)
    stats_2 = idx_2.ensure_indexed()

    assert stats_2.total_chunks == 2
    assert stats_2.cache_hits == 2
    assert stats_2.cache_misses == 0
    assert embedder_2.embed_calls == 0


def test_policy_index_only_reembeds_modified_chunk(tmp_path):
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    policy_file = policies_dir / "refund_policy.txt"
    policy_file.write_text(
        "Title\n\n## 1. Window\n30-day post-delivery claim window.\n\n## 2. Samples\nRetain 2 kg resin sample.",
        encoding="utf-8",
    )
    cache_path = tmp_path / "embeddings.json"

    idx_1 = PolicyIndex(embedder=FakeEmbedder(model="fake-v1"), policies_dir=policies_dir, cache_path=cache_path)
    idx_1.ensure_indexed()

    # Edit only Section 2; Section 1 hash stays unchanged
    policy_file.write_text(
        "Title\n\n## 1. Window\n30-day post-delivery claim window.\n\n## 2. Samples\nRetain 5 kg sealed sample.",
        encoding="utf-8",
    )
    embedder_2 = FakeEmbedder(model="fake-v1")
    idx_2 = PolicyIndex(embedder=embedder_2, policies_dir=policies_dir, cache_path=cache_path)
    stats_2 = idx_2.ensure_indexed()

    assert stats_2.total_chunks == 2
    assert stats_2.cache_hits == 1
    assert stats_2.cache_misses == 1
    assert len(embedder_2.embedded_texts) == 1
    assert "5 kg" in embedder_2.embedded_texts[0]


def test_chunk_hash_changes_when_model_changes():
    assert chunk_hash("same text", "model-a") != chunk_hash("same text", "model-b")


# --- Real Meridian Polymers policy corpus retrieval ---------------------------
def test_real_policy_corpus_has_4_to_6_docs_and_focused_chunks(tmp_path):
    txt_files = sorted(DEFAULT_POLICIES_DIR.glob("*.txt"))
    assert 4 <= len(txt_files) <= 6
    assert any(p.name == "refund_policy.txt" for p in txt_files)

    idx = PolicyIndex(embedder=FakeEmbedder(), cache_path=tmp_path / "emb.json")
    chunks = idx.load_chunks()
    assert len(chunks) >= 12
    assert all(len(c.text.split()) <= 250 for c in chunks)


@pytest.mark.parametrize(
    "query,expected_source",
    [
        ("30 day post-delivery credit claim window torn jumbo bag liner 2 kg retained sample", "refund_policy.txt"),
        ("QC hold pending release confidential interim laboratory MFI reading disclosure", "quality_and_coa_policy.txt"),
        ("EU 10/2011 food-contact migration declaration legal indemnification urgent escalation", "escalation_policy.txt"),
        ("blown-film LDPE post-consumer recycled PCR PET supported virgin resin grades", "product_grades_datasheet.txt"),
        ("CIF FOB Incoterms vessel transit delay port congestion partial refund", "shipping_policy.txt"),
    ],
)
def test_real_corpus_ranks_relevant_policy_first(tmp_path, query, expected_source):
    idx = PolicyIndex(embedder=FakeEmbedder(), cache_path=tmp_path / "emb.json")
    res = idx.search(query, top_k=3)
    assert len(res["results"]) == 3
    assert res["results"][0]["source"] == expected_source
    assert res["results"][0]["chunk_id"].startswith(f"{expected_source}#chunk-")
    # Scores must be descending
    scores = [r["score"] for r in res["results"]]
    assert scores == sorted(scores, reverse=True)


def test_topk_sensitivity_returns_broader_context_at_k3_than_k1(tmp_path):
    idx = PolicyIndex(embedder=FakeEmbedder(), cache_path=tmp_path / "emb.json")
    query = "PET yellowing delivered 52 days ago 30-day claim window and MP-PET B80 pre-drying temperature"
    res_k1 = idx.search(query, top_k=1)
    res_k3 = idx.search(query, top_k=3)
    assert len(res_k1["results"]) == 1
    assert len(res_k3["results"]) == 3
    sources_k3 = {r["source"] for r in res_k3["results"]}
    assert len(sources_k3) >= 2
