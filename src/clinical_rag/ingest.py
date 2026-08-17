"""Ingestion pipeline: validate → PII-scrub → chunk → embed → index.

Every document passes a data-quality gate before it can enter the index;
every ingestion is audit-logged. Rejects are reported, never silently dropped.

Run:  python -m clinical_rag.ingest --corpus data/corpus.jsonl
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_text
from .config import settings
from .embeddings import Embedder
from .pii import scrub

REQUIRED_FIELDS = {"doc_id", "title", "body"}


@dataclass
class IngestReport:
    ingested: int = 0
    rejected: int = 0
    chunks: int = 0
    redactions: int = 0
    rejects: list[str] | None = None

    def __post_init__(self) -> None:
        self.rejects = self.rejects or []


def validate(doc: dict) -> str | None:
    """Data-quality gate. Returns a rejection reason, or None if the doc passes."""
    missing = REQUIRED_FIELDS - doc.keys()
    if missing:
        return f"missing fields: {sorted(missing)}"
    if not str(doc["body"]).strip():
        return "empty body"
    if len(str(doc["body"])) < 100:
        return "body too short (<100 chars) — likely extraction failure"
    return None


def ingest_corpus(corpus_path: Path, embedder: Embedder | None = None) -> IngestReport:
    from . import db  # lazy: keeps validate() importable without a DB driver installed

    embedder = embedder or Embedder()
    report = IngestReport()

    docs = [json.loads(line) for line in corpus_path.read_text().splitlines() if line.strip()]

    with db.get_conn() as conn:
        for doc in docs:
            reason = validate(doc)
            if reason:
                report.rejected += 1
                report.rejects.append(f"{doc.get('doc_id', '?')}: {reason}")
                db.audit(conn, "ingest", "reject", {"doc_id": doc.get("doc_id"), "reason": reason})
                continue

            scrubbed = scrub(doc["body"])
            report.redactions += sum(scrubbed.redactions.values())

            metadata = {k: v for k, v in doc.items() if k not in {"body"}}
            db.upsert_document(conn, doc["doc_id"], doc["title"], metadata)

            chunks = chunk_text(
                doc["doc_id"], scrubbed.text, settings.chunk_size, settings.chunk_overlap
            )
            embeddings = embedder.embed([c.text for c in chunks])
            db.insert_chunks(
                conn, [(c.doc_id, c.chunk_index, c.text, e) for c, e in zip(chunks, embeddings)]
            )
            report.ingested += 1
            report.chunks += len(chunks)
            db.audit(
                conn,
                "ingest",
                "ingest_ok",
                {"doc_id": doc["doc_id"], "chunks": len(chunks), "redactions": scrubbed.redactions},
            )
        conn.commit()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    args = parser.parse_args()

    from . import db as _db
    _db.init_db()
    report = ingest_corpus(args.corpus)
    print(
        f"Ingested {report.ingested} docs ({report.chunks} chunks, "
        f"{report.redactions} PII redactions); rejected {report.rejected}."
    )
    for r in report.rejects:
        print(f"  REJECTED {r}")


if __name__ == "__main__":
    main()
