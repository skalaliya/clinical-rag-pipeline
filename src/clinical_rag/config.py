"""Central configuration via environment variables (12-factor style)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


@dataclass(frozen=True)
class Settings:
    # Postgres / pgvector
    pg_host: str = field(default_factory=lambda: _env("PG_HOST", "localhost"))
    pg_port: int = field(default_factory=lambda: int(_env("PG_PORT", "5432")))
    pg_db: str = field(default_factory=lambda: _env("PG_DB", "clinical_rag"))
    pg_user: str = field(default_factory=lambda: _env("PG_USER", "rag"))
    pg_password: str = field(default_factory=lambda: _env("PG_PASSWORD", "rag"))

    # Embeddings: "st" (sentence-transformers) or "hash" (dependency-free, for tests/CI)
    embedding_backend: str = field(default_factory=lambda: _env("EMBEDDING_BACKEND", "st"))
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    embedding_dim: int = field(default_factory=lambda: int(_env("EMBEDDING_DIM", "384")))

    # Generation: "ollama" for LLM answers, "extractive" for zero-dependency demo mode
    generation_backend: str = field(default_factory=lambda: _env("GENERATION_BACKEND", "extractive"))
    ollama_base_url: str = field(
        default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "llama3.2:3b"))

    # Chunking
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "700")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "120")))

    # Retrieval
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))

    @property
    def pg_dsn(self) -> str:
        return (
            f"host={self.pg_host} port={self.pg_port} dbname={self.pg_db} "
            f"user={self.pg_user} password={self.pg_password}"
        )


settings = Settings()
