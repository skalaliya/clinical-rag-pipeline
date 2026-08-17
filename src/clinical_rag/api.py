"""FastAPI service exposing the RAG pipeline.

Endpoints:
  GET  /health   — liveness + index stats
  POST /query    — question in, grounded answer + citations out
  POST /ingest   — (re)ingest the synthetic corpus

Run:  uvicorn clinical_rag.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import db
from .config import settings
from .embeddings import Embedder
from .ingest import ingest_corpus
from .rag import ask
from .synth_data import generate_corpus

app = FastAPI(
    title="clinical-rag-pipeline",
    description="Governed RAG over synthetic clinical literature — demo of production patterns.",
    version="0.1.0",
)

_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["Does PRP help knee osteoarthritis?"])


class IngestRequest(BaseModel):
    n_docs: int = Field(default=40, ge=1, le=500)
    seed: int = 42


@app.on_event("startup")
def startup() -> None:
    db.init_db()


@app.get("/health")
def health() -> dict:
    with db.get_conn() as conn:
        docs = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
        chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return {
        "status": "ok",
        "documents": docs,
        "chunks": chunks,
        "embedding_backend": settings.embedding_backend,
        "generation_backend": settings.generation_backend,
    }


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    import json

    corpus_path = Path("data/corpus.jsonl")
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    with corpus_path.open("w") as f:
        for doc in generate_corpus(req.n_docs, req.seed):
            f.write(json.dumps(doc) + "\n")

    report = ingest_corpus(corpus_path, get_embedder())
    return {
        "ingested": report.ingested,
        "chunks": report.chunks,
        "rejected": report.rejected,
        "pii_redactions": report.redactions,
    }


@app.post("/query")
def query(req: QueryRequest) -> dict:
    answer = ask(req.question, get_embedder())
    return {
        "question": answer.question,
        "answer": answer.answer,
        "citations": answer.citations,
        "backend": answer.backend,
        "passages": [
            {"doc_id": p["doc_id"], "title": p["title"], "score": round(p["score"], 3)}
            for p in answer.passages
        ],
    }
