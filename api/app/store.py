"""Where documents, chunks and vectors live.

PgStore is the real one: PostgreSQL with pgvector and an HNSW index.
MemoryStore has the same behaviour for local runs and fast tests.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from typing import Iterable, Protocol

import numpy as np

from .pdf import Chunk


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    filename: str
    sha256: str
    pages: int
    chunks: int
    sample: bool = False
    owner: str | None = None
    source_url: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class Hit:
    doc_id: str
    index: int
    page: int
    text: str
    score: float


def new_id() -> str:
    return str(uuid.uuid4())


class Store(Protocol):
    def add_document(self, doc: Document, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def get_document(self, doc_id: str) -> Document | None: ...
    def find_sample(self, sha256: str) -> Document | None: ...
    def visible_documents(self, owner: str | None) -> list[Document]: ...
    def count_owned(self, owner: str) -> int: ...
    def delete_document(self, doc_id: str) -> None: ...
    def delete_uploads_before(self, cutoff: datetime) -> int: ...
    def search(self, vector: np.ndarray, doc_ids: list[str], k: int) -> list[Hit]: ...
    def chunk_texts(self, doc_id: str, indexes: Iterable[int]) -> dict[int, tuple[int, str]]: ...
    def bump_usage(self, key: str, day: date) -> int: ...
    def counts(self) -> dict[str, int]: ...


def _sort_docs(docs: Iterable[Document]) -> list[Document]:
    return sorted(docs, key=lambda d: (not d.sample, d.created_at if not d.sample else datetime.min.replace(tzinfo=timezone.utc), d.title))


class MemoryStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._docs: dict[str, Document] = {}
        self._chunks: dict[str, list[Chunk]] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._usage: dict[tuple[str, date], int] = {}

    def add_document(self, doc, chunks, vectors):
        with self._lock:
            self._docs[doc.id] = replace(doc, chunks=len(chunks))
            self._chunks[doc.id] = list(chunks)
            self._vectors[doc.id] = np.asarray(vectors, dtype=np.float32)

    def get_document(self, doc_id):
        return self._docs.get(doc_id)

    def find_sample(self, sha256):
        return next((d for d in self._docs.values() if d.sample and d.sha256 == sha256), None)

    def visible_documents(self, owner):
        return _sort_docs(d for d in self._docs.values() if d.sample or (owner and d.owner == owner))

    def count_owned(self, owner):
        return sum(1 for d in self._docs.values() if d.owner == owner)

    def delete_document(self, doc_id):
        with self._lock:
            self._docs.pop(doc_id, None)
            self._chunks.pop(doc_id, None)
            self._vectors.pop(doc_id, None)

    def delete_uploads_before(self, cutoff):
        old = [d.id for d in self._docs.values() if not d.sample and d.created_at < cutoff]
        for doc_id in old:
            self.delete_document(doc_id)
        return len(old)

    def search(self, vector, doc_ids, k):
        hits: list[Hit] = []
        for doc_id in doc_ids:
            if doc_id not in self._vectors:
                continue
            scores = self._vectors[doc_id] @ vector
            for i in np.argsort(-scores)[:k]:
                c = self._chunks[doc_id][i]
                hits.append(Hit(doc_id, c.index, c.page, c.text, float(scores[i])))
        hits.sort(key=lambda h: -h.score)
        return hits[:k]

    def chunk_texts(self, doc_id, indexes):
        chunks = self._chunks.get(doc_id, [])
        return {i: (chunks[i].page, chunks[i].text) for i in indexes if 0 <= i < len(chunks)}

    def bump_usage(self, key, day):
        with self._lock:
            self._usage[(key, day)] = self._usage.get((key, day), 0) + 1
            return self._usage[(key, day)]

    def counts(self):
        return {"documents": len(self._docs), "chunks": sum(len(c) for c in self._chunks.values())}


SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
  id uuid PRIMARY KEY,
  title text NOT NULL,
  filename text NOT NULL,
  sha256 text NOT NULL,
  pages int NOT NULL,
  chunks int NOT NULL,
  sample boolean NOT NULL DEFAULT false,
  owner text,
  source_url text,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS documents_owner_idx ON documents (owner);
CREATE UNIQUE INDEX IF NOT EXISTS documents_sample_sha_idx ON documents (sha256) WHERE sample;
CREATE TABLE IF NOT EXISTS chunks (
  doc_id uuid NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
  idx int NOT NULL,
  page int NOT NULL,
  text text NOT NULL,
  embedding vector(384) NOT NULL,
  PRIMARY KEY (doc_id, idx)
);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE TABLE IF NOT EXISTS usage (
  key text NOT NULL,
  day date NOT NULL,
  count int NOT NULL DEFAULT 0,
  PRIMARY KEY (key, day)
);
"""

_DOC_COLS = "id::text, title, filename, sha256, pages, chunks, sample, owner, source_url, created_at"


def _doc(row) -> Document:
    return Document(*row)


class PgStore:
    def __init__(self, url: str, min_size: int = 1, max_size: int = 6) -> None:
        import psycopg
        from pgvector.psycopg import register_vector
        from psycopg_pool import ConnectionPool

        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute(SCHEMA)
        self._pool = ConnectionPool(url, min_size=min_size, max_size=max_size, configure=register_vector, open=True)

    def close(self) -> None:
        self._pool.close()

    def add_document(self, doc, chunks, vectors):
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO documents (id, title, filename, sha256, pages, chunks, sample, owner, source_url, created_at)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (doc.id, doc.title, doc.filename, doc.sha256, doc.pages, len(chunks), doc.sample, doc.owner, doc.source_url, doc.created_at),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (doc_id, idx, page, text, embedding) VALUES (%s, %s, %s, %s, %s)",
                    [(doc.id, c.index, c.page, c.text, np.asarray(v, dtype=np.float32)) for c, v in zip(chunks, vectors)],
                )

    def get_document(self, doc_id):
        try:
            uuid.UUID(doc_id)
        except ValueError:
            return None
        with self._pool.connection() as conn:
            row = conn.execute(f"SELECT {_DOC_COLS} FROM documents WHERE id = %s", (doc_id,)).fetchone()
        return _doc(row) if row else None

    def find_sample(self, sha256):
        with self._pool.connection() as conn:
            row = conn.execute(f"SELECT {_DOC_COLS} FROM documents WHERE sample AND sha256 = %s", (sha256,)).fetchone()
        return _doc(row) if row else None

    def visible_documents(self, owner):
        with self._pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {_DOC_COLS} FROM documents WHERE sample OR (owner IS NOT NULL AND owner = %s)", (owner,)
            ).fetchall()
        return _sort_docs(_doc(r) for r in rows)

    def count_owned(self, owner):
        with self._pool.connection() as conn:
            return conn.execute("SELECT count(*) FROM documents WHERE owner = %s", (owner,)).fetchone()[0]

    def delete_document(self, doc_id):
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))

    def delete_uploads_before(self, cutoff):
        with self._pool.connection() as conn:
            return conn.execute("DELETE FROM documents WHERE NOT sample AND created_at < %s", (cutoff,)).rowcount

    def search(self, vector, doc_ids, k):
        if not doc_ids:
            return []
        with self._pool.connection() as conn, conn.transaction():
            # The HNSW index is filtered by document after the scan, so let it keep
            # scanning until it has k rows from the chosen documents.
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            conn.execute("SET LOCAL hnsw.ef_search = 100")
            rows = conn.execute(
                "SELECT doc_id::text, idx, page, text, 1 - (embedding <=> %s) AS score FROM chunks"
                " WHERE doc_id = ANY(%s::uuid[]) ORDER BY embedding <=> %s LIMIT %s",
                (np.asarray(vector, dtype=np.float32), doc_ids, np.asarray(vector, dtype=np.float32), k),
            ).fetchall()
        hits = [Hit(r[0], r[1], r[2], r[3], float(r[4])) for r in rows]
        hits.sort(key=lambda h: -h.score)
        return hits

    def chunk_texts(self, doc_id, indexes):
        indexes = list(indexes)
        if not indexes:
            return {}
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT idx, page, text FROM chunks WHERE doc_id = %s AND idx = ANY(%s)", (doc_id, indexes)
            ).fetchall()
        return {r[0]: (r[1], r[2]) for r in rows}

    def bump_usage(self, key, day):
        with self._pool.connection() as conn:
            return conn.execute(
                "INSERT INTO usage (key, day, count) VALUES (%s, %s, 1)"
                " ON CONFLICT (key, day) DO UPDATE SET count = usage.count + 1 RETURNING count",
                (key, day),
            ).fetchone()[0]

    def counts(self):
        with self._pool.connection() as conn:
            docs, chunks = conn.execute("SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks)").fetchone()
        return {"documents": docs, "chunks": chunks}
