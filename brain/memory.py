"""Semantic memory with BGE-small embeddings, FAISS, and SQLite metadata."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from common.config import MemoryConfig
from common.interfaces import MemoryStore
from common.schemas import MemoryHit


class BgeEmbedder:
    """BGE-small sentence embeddings on CPU."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None
        self._lock = threading.RLock()

    def _ensure(self) -> Any:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name, device=self.device)
            return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2 normalized float32 embeddings."""
        with self._lock:
            model = self._ensure()
            vectors = model.encode(
                list(texts),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.asarray(vectors, dtype=np.float32)


class FaissMemoryStore(MemoryStore):
    """FAISS inner product index over normalized vectors plus SQLite metadata."""

    def __init__(self, cfg: MemoryConfig, embedder: Any | None = None) -> None:
        self.cfg = cfg
        self.embedder = embedder if embedder is not None else BgeEmbedder(cfg.embed.model, cfg.embed.device)
        self.dim = cfg.embed.dim
        self.index_path = Path(cfg.index.path)
        self.sqlite_path = Path(cfg.sqlite.path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.sqlite_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()
        self.index = self._load_or_build_index()
        self.prune()

    def _init_db(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                type TEXT,
                source TEXT,
                text TEXT NOT NULL,
                evidence_path TEXT,
                deleted INTEGER NOT NULL DEFAULT 0,
                faiss_row INTEGER UNIQUE,
                vector BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            """
        )
        self._conn.commit()

    def _rows(self) -> list[sqlite3.Row]:
        return self._conn.execute("SELECT faiss_row, vector FROM memories ORDER BY faiss_row").fetchall()

    def _persist_index(self, index: Any | None = None) -> None:
        target = index if index is not None else self.index
        temp = self.index_path.with_suffix(self.index_path.suffix + ".tmp")
        faiss.write_index(target, str(temp))
        os.replace(temp, self.index_path)

    def _load_or_build_index(self) -> Any:
        rows = self._rows()
        if self.index_path.is_file():
            try:
                index = faiss.read_index(str(self.index_path))
                if index.d == self.dim and index.ntotal == len(rows):
                    return index
            except Exception:
                pass
        index = faiss.IndexFlatIP(self.dim)
        if rows:
            vectors = np.vstack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
            faiss.normalize_L2(vectors)
            index.add(vectors)
            self.index = index
            self._persist_index(index)
        return index

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(self.embedder.encode(texts), dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"embedding dim {vectors.shape[1]} does not match configured dim {self.dim}")
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def add(self, text: str, meta: dict[str, Any]) -> str:
        """Store one memory and return its id."""
        if not text or not text.strip():
            raise ValueError("memory text is empty")
        meta = dict(meta or {})
        ts = float(meta.get("ts", time.time()))
        memory_type = str(meta.get("type", "note"))
        source = str(meta.get("source", "user"))
        evidence = meta.get("evidence_path")
        memory_id = str(meta.get("id") or uuid.uuid4().hex[:16])
        vector = self._embed([text])
        faiss.normalize_L2(vector)
        with self._lock:
            row = self.index.ntotal
            self.index.add(vector)
            self._conn.execute(
                """
                INSERT INTO memories (id, ts, type, source, text, evidence_path, deleted, faiss_row, vector)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (memory_id, ts, memory_type, source, text, evidence, row, vector[0].tobytes()),
            )
            self._conn.commit()
            self._persist_index()
        return memory_id

    @staticmethod
    def _time_bounds(filters: dict[str, Any]) -> tuple[float | None, float | None]:
        if filters.get("since") is not None or filters.get("until") is not None:
            since = filters.get("since")
            until = filters.get("until")
            return (float(since) if since is not None else None, float(until) if until is not None else None)
        raw = filters.get("time_range")
        if not raw:
            return None, None
        key = str(raw).strip().lower().replace("_", " ").replace("-", " ")
        now = time.time()
        midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        if key in {"last hour", "past hour", "hour"}:
            return now - 3600, None
        if key == "today":
            return midnight.timestamp(), None
        if key == "yesterday":
            start = midnight - timedelta(days=1)
            return start.timestamp(), midnight.timestamp()
        if key in {"last day", "last 24 hours", "last twenty four hours"}:
            return now - 86400, None
        if key in {"last week", "past week"}:
            return now - 7 * 86400, None
        return None, None

    def search(self, query: str, k: int = 5, filters: dict[str, Any] | None = None) -> list[MemoryHit]:
        """Return the k most relevant memories, optionally time or type filtered."""
        filters = filters or {}
        with self._lock:
            if self.index.ntotal == 0:
                return []
        vector = self._embed([query])
        faiss.normalize_L2(vector)
        with self._lock:
            if self.index.ntotal == 0:
                return []
            search_k = min(self.index.ntotal, max(k * 5, k))
            scores, rows = self.index.search(vector, search_k)
        pairs = [(int(row), float(score)) for row, score in zip(rows[0], scores[0]) if row >= 0]
        if not pairs:
            return []
        faiss_rows = [row for row, _ in pairs]
        placeholders = ",".join("?" for _ in faiss_rows)
        sql = (
            "SELECT id, ts, type, source, text, evidence_path, faiss_row FROM memories "
            f"WHERE faiss_row IN ({placeholders}) AND deleted = 0"
        )
        with self._lock:
            db_rows = {int(row["faiss_row"]): row for row in self._conn.execute(sql, faiss_rows)}
        since, until = self._time_bounds(filters)
        wanted_type = filters.get("type")
        wanted_source = filters.get("source")
        hits: list[MemoryHit] = []
        for row_id, score in pairs:
            row = db_rows.get(row_id)
            if row is None:
                continue
            if since is not None and row["ts"] < since:
                continue
            if until is not None and row["ts"] > until:
                continue
            if wanted_type is not None and row["type"] != wanted_type:
                continue
            if wanted_source is not None and row["source"] != wanted_source:
                continue
            hits.append(
                MemoryHit(
                    id=row["id"],
                    text=row["text"],
                    score=score,
                    meta={
                        "ts": row["ts"],
                        "type": row["type"],
                        "source": row["source"],
                        "evidence_path": row["evidence_path"],
                    },
                )
            )
            if len(hits) >= k:
                break
        return hits

    def delete(self, memory_id: str) -> bool:
        """Soft delete one memory by id."""
        with self._lock:
            cursor = self._conn.execute("UPDATE memories SET deleted = 1 WHERE id = ? AND deleted = 0", (memory_id,))
            self._conn.commit()
            return cursor.rowcount > 0

    def prune(self) -> None:
        """Apply retention by age and total item count."""
        days = self.cfg.retention.days
        max_items = self.cfg.retention.max_items
        now = time.time()
        with self._lock:
            if days > 0:
                self._conn.execute(
                    "UPDATE memories SET deleted = 1 WHERE deleted = 0 AND ts < ?",
                    (now - days * 86400,),
                )
            if max_items > 0:
                self._conn.execute(
                    """
                    UPDATE memories SET deleted = 1 WHERE faiss_row IN (
                        SELECT faiss_row FROM memories WHERE deleted = 0
                        ORDER BY ts DESC LIMIT -1 OFFSET ?
                    )
                    """,
                    (max_items,),
                )
            self._conn.commit()

    def count(self, include_deleted: bool = False) -> int:
        """Return the number of stored memories."""
        sql = "SELECT COUNT(*) AS n FROM memories" if include_deleted else "SELECT COUNT(*) AS n FROM memories WHERE deleted = 0"
        with self._lock:
            return int(self._conn.execute(sql).fetchone()["n"])

    def close(self) -> None:
        """Persist the index and close SQLite."""
        with self._lock:
            if self.index.ntotal > 0:
                self._persist_index()
            self._conn.close()

    def __enter__(self) -> "FaissMemoryStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def create_memory_store(cfg: MemoryConfig) -> FaissMemoryStore:
    """Build a FAISS memory store from config."""
    return FaissMemoryStore(cfg)
