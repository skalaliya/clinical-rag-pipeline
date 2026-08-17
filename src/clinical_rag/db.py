"""Postgres + pgvector storage layer with an audit trail.

Raw SQL by design — the schema is small and explicit SQL keeps the demo
readable. Every query against the index is recorded in `audit_log`
(who / what / when / how many results) — the pattern regulated environments
require.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg

from .config import settings

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    text         TEXT NOT NULL,
    embedding    vector(%(dim)s) NOT NULL,
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS audit_log (
    id           BIGSERIAL PRIMARY KEY,
    actor        TEXT NOT NULL,
    action       TEXT NOT NULL,
    detail       JSONB NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


@contextmanager
def get_conn() -> Iterator[psycopg.Connection]:
    with psycopg.connect(settings.pg_dsn) as conn:
        yield conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(SCHEMA % {"dim": settings.embedding_dim})
        conn.commit()


def upsert_document(conn: psycopg.Connection, doc_id: str, title: str, metadata: dict) -> None:
    conn.execute(
        """
        INSERT INTO documents (doc_id, title, metadata)
        VALUES (%s, %s, %s)
        ON CONFLICT (doc_id) DO UPDATE SET title = EXCLUDED.title, metadata = EXCLUDED.metadata
        """,
        (doc_id, title, json.dumps(metadata)),
    )


def insert_chunks(conn: psycopg.Connection, rows: list[tuple[str, int, str, list[float]]]) -> None:
    conn.cursor().executemany(
        """
        INSERT INTO chunks (doc_id, chunk_index, text, embedding)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (doc_id, chunk_index) DO UPDATE
            SET text = EXCLUDED.text, embedding = EXCLUDED.embedding
        """,
        [(d, i, t, str(e)) for d, i, t, e in rows],
    )


def search(conn: psycopg.Connection, query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
    cur = conn.execute(
        """
        SELECT c.doc_id, c.chunk_index, c.text, d.title,
               1 - (c.embedding <=> %s::vector) AS score
        FROM chunks c
        JOIN documents d USING (doc_id)
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
        """,
        (str(query_embedding), str(query_embedding), top_k),
    )
    cols = [c.name for c in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def audit(conn: psycopg.Connection, actor: str, action: str, detail: dict) -> None:
    conn.execute(
        "INSERT INTO audit_log (actor, action, detail) VALUES (%s, %s, %s)",
        (actor, action, json.dumps(detail)),
    )
