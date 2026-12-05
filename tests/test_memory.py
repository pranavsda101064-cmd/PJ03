"""Tests for the FAISS plus SQLite semantic memory store."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from brain.memory import FaissMemoryStore
from common.config import load_memory

GROUPS = [["key", "bag"], ["door", "person"], ["dog", "cup"], ["glass", "phone"]]


class FakeEmbedder:
    def __init__(self, dim: int = 4):
        self.dim = dim
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        vectors = []
        for text in texts:
            lowered = text.lower()
            vector = np.array([sum(lowered.count(word) for word in group) for group in GROUPS], dtype=np.float32)
            if not vector.any():
                vector[:] = 0.01
            norm = float(np.linalg.norm(vector))
            if norm:
                vector = vector / norm
            vectors.append(vector[: self.dim])
        return np.vstack(vectors)


class BlockingEmbedder:
    def __init__(self, dim: int = 4):
        self.dim = dim
        self.started = threading.Event()
        self.release = threading.Event()

    def encode(self, texts):
        self.started.set()
        if not self.release.wait(timeout=5.0):
            raise RuntimeError("embedding was not released")
        return np.ones((len(texts), self.dim), dtype=np.float32)


def make_store(tmp_path: Path, embedder=None) -> FaissMemoryStore:
    cfg = load_memory()
    cfg.index.path = str(tmp_path / "memory.faiss")
    cfg.sqlite.path = str(tmp_path / "memory.sqlite")
    cfg.embed.dim = 4
    cfg.retention.days = 0
    cfg.retention.max_items = 0
    return FaissMemoryStore(cfg, embedder=embedder or FakeEmbedder())


def test_semantic_search_finds_keys(tmp_path):
    store = make_store(tmp_path)
    try:
        store.add("The keys are in the blue bag", {"type": "note", "ts": 100.0})
        store.add("An unknown person entered the front door", {"type": "event", "ts": 101.0})
        store.add("The dog barked loudly", {"type": "event", "ts": 102.0})
        hits = store.search("where did I put my keys", k=2)
        assert hits
        assert "keys" in hits[0].text.lower()
    finally:
        store.close()


def test_search_embedding_does_not_block_count(tmp_path):
    store = make_store(tmp_path)
    store.add("keys in the blue bag", {"type": "note", "ts": 1.0})
    blocker = BlockingEmbedder()
    store.embedder = blocker
    errors: list[BaseException] = []

    def run_search() -> None:
        try:
            store.search("keys", k=1)
        except BaseException as exc:
            errors.append(exc)

    search_thread = threading.Thread(target=run_search, daemon=True)
    search_thread.start()
    assert blocker.started.wait(timeout=2.0)

    count_result: list[int] = []

    def run_count() -> None:
        count_result.append(store.count())

    count_thread = threading.Thread(target=run_count, daemon=True)
    count_thread.start()
    count_thread.join(timeout=0.5)
    blocked = count_thread.is_alive()
    blocker.release.set()
    search_thread.join(timeout=5.0)
    count_thread.join(timeout=5.0)
    try:
        assert not blocked, "memory count blocked while search was embedding"
        assert count_result == [1]
        assert not search_thread.is_alive()
        assert not count_thread.is_alive()
        assert not errors
    finally:
        store.close()


def test_fifty_mixed_memories(tmp_path):
    store = make_store(tmp_path)
    try:
        for index in range(50):
            if index % 4 == 0:
                text = f"keys and bag note number {index}"
                memory_type = "note"
            elif index % 4 == 1:
                text = f"person at the door event number {index}"
                memory_type = "event"
            elif index % 4 == 2:
                text = f"dog near the cup event number {index}"
                memory_type = "event"
            else:
                text = f"glass and phone note number {index}"
                memory_type = "note"
            store.add(text, {"type": memory_type, "ts": float(index)})
        assert store.count() == 50
        hits = store.search("keys and bag", k=3)
        assert len(hits) == 3
        assert all("key" in hit.text.lower() or "bag" in hit.text.lower() for hit in hits)
    finally:
        store.close()


def test_persistence_across_restart(tmp_path):
    store = make_store(tmp_path)
    store.add("The keys are in the blue bag", {"type": "note", "ts": 1.0})
    store.add("A person entered the door", {"type": "event", "ts": 2.0})
    store.close()

    reopened = make_store(tmp_path)
    try:
        assert reopened.count() == 2
        hits = reopened.search("keys", k=1)
        assert hits
        assert "keys" in hits[0].text.lower()
    finally:
        reopened.close()


def test_time_range_filters(tmp_path):
    store = make_store(tmp_path)
    now = time.time()
    midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday_ts = (midnight - timedelta(hours=1)).timestamp()
    try:
        store.add("keys seen just now", {"type": "note", "ts": now})
        store.add("keys seen yesterday", {"type": "note", "ts": yesterday_ts})
        recent = store.search("keys", k=5, filters={"time_range": "last hour"})
        assert recent
        assert all(hit.meta["ts"] >= now - 3600 for hit in recent)
        yesterday = store.search("keys", k=5, filters={"time_range": "yesterday"})
        assert yesterday
        assert all(yesterday_ts <= hit.meta["ts"] < midnight.timestamp() for hit in yesterday)
    finally:
        store.close()


def test_since_until_and_type_filters(tmp_path):
    store = make_store(tmp_path)
    try:
        store.add("keys note", {"type": "note", "ts": 500.0})
        store.add("keys event", {"type": "event", "ts": 1500.0})
        filtered = store.search("keys", k=5, filters={"since": 1000.0, "type": "event"})
        assert len(filtered) == 1
        assert filtered[0].meta["type"] == "event"
    finally:
        store.close()


def test_soft_delete_hides_memory(tmp_path):
    store = make_store(tmp_path)
    try:
        memory_id = store.add("secret keys", {"type": "note", "ts": 1.0})
        assert store.delete(memory_id) is True
        hits = store.search("keys", k=10)
        assert all(hit.id != memory_id for hit in hits)
        assert store.count() == 0
        assert store.count(include_deleted=True) == 1
    finally:
        store.close()


def test_dimension_mismatch_raises(tmp_path):
    store = make_store(tmp_path, embedder=FakeEmbedder(dim=3))
    try:
        with pytest.raises(ValueError):
            store.add("keys", {"type": "note"})
    finally:
        store.close()


@pytest.mark.timeout(300)
def test_real_bge_semantic_search(tmp_path):
    cfg = load_memory()
    cfg.index.path = str(tmp_path / "bge.faiss")
    cfg.sqlite.path = str(tmp_path / "bge.sqlite")
    cfg.retention.days = 0
    cfg.retention.max_items = 0
    store = FaissMemoryStore(cfg)
    try:
        store.add("The keys are in the blue bag", {"type": "note", "ts": time.time()})
        store.add("An unknown person entered the front door", {"type": "event", "ts": time.time()})
        store.add("The kitchen tap was left running", {"type": "note", "ts": time.time()})
        hits = store.search("where did I leave my keys?", k=1)
        assert hits
        assert "keys" in hits[0].text.lower()
    finally:
        store.close()
