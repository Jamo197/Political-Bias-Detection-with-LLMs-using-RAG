"""Tests for rag/ingest (config, deterministic ids, Qdrant schema in memory) and rag/eval_chunker."""

import pytest

from rag.ingest import config
from rag.ingest.chunker import chunk_uuid, speech_uuid


def test_four_embedders_configured():
    assert set(config.MODELS) == {"e5", "bge", "jina", "qwen3"}
    for key in config.MODELS:
        cfg = config.get_model_config(key)
        assert cfg.target_dim == 1024  # all stored at 1024 dimensions
        assert cfg.collection.startswith("chunks_")
    assert config.get_model_config("bge").hybrid_sparse  # only bge-m3 supports hybrid


def test_unknown_embedder_raises():
    with pytest.raises(ValueError):
        config.get_model_config("nope")


def test_chunk_ids_are_deterministic_and_distinct():
    assert chunk_uuid("ID1", 0) == chunk_uuid("ID1", 0)
    assert chunk_uuid("ID1", 0) != chunk_uuid("ID1", 1)
    assert chunk_uuid("ID1", 0) != speech_uuid("ID1")


def test_chunk_limits():
    assert config.MAX_CHUNK_CHARS == 2000
    assert config.MIN_CHUNK_CHARS == 200


def test_collections_created_in_memory_qdrant():
    qdrant = pytest.importorskip("qdrant_client")
    from rag.ingest.schema import ensure_chunk_collection

    client = qdrant.QdrantClient(":memory:")
    for key in ("e5", "bge"):
        cfg = config.get_model_config(key)
        ensure_chunk_collection(client, cfg)
        assert client.collection_exists(cfg.collection)


@pytest.mark.slow
def test_semantic_chunker_respects_max_length():
    """Loads multilingual-e5-small from Hugging Face (first run downloads ~500 MB)."""
    from rag.ingest.chunker import CorpusChunker

    text = " ".join(f"Satz Nummer {i} handelt von Haushaltspolitik und Steuern." for i in range(200))
    chunker = CorpusChunker()
    chunks = chunker._split_text(text)
    assert chunks
    assert all(len(c["text"]) <= config.MAX_CHUNK_CHARS for c in chunks)
