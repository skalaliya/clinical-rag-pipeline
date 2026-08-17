# clinical-rag-pipeline

Governed Retrieval-Augmented Generation over clinical literature: **validate → PII-scrub → chunk → embed → pgvector → cited answers**, with an audit trail on every ingestion and query, and a retrieval-quality gate in CI.

> **Why this exists:** public demo distilled from a production clinical AI platform I architect at Integrant (multi-product, per-site rollouts, 21 CFR 11 / ALCOA+ governance). The production code and data are private — this repo reproduces the architecture and core patterns on a **fully synthetic corpus** generated inside the repo. No real patient data, no real trials.

[![CI](https://github.com/skalaliya/clinical-rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/skalaliya/clinical-rag-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![pgvector](https://img.shields.io/badge/pgvector-Postgres%2016-336791?logo=postgresql&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API--first-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Architecture

```mermaid
flowchart LR
  subgraph "Ingestion (governed)"
    A[Synthetic clinical<br/>corpus generator] --> B{Data-quality<br/>gate}
    B -- reject + reason --> R[Audit log]
    B -- pass --> C[PII scrub]
    C --> D[Sentence-aware<br/>chunking + overlap]
    D --> E[Embed<br/>MiniLM local]
    E --> F[(pgvector<br/>HNSW index)]
  end
  subgraph "Serving"
    Q[Question] --> G[Embed query]
    G --> F
    F --> H[Top-k passages]
    H --> I[Answer + citations<br/>extractive or Ollama]
  end
  C -.redaction counts.-> R
  Q -.every query logged.-> R
```

**The governance patterns are the point** — they're what separate a RAG toy from a clinical-grade pipeline:

- **Data-quality gate**: documents are validated before indexing; rejects are reported with reasons and audit-logged, never silently dropped.
- **PII scrubbing**: every document passes a redaction pass (emails, phone numbers, Medicare-style numbers, MRNs, DOBs) — defence in depth even for "already de-identified" data.
- **Audit trail**: every ingestion and every query is recorded (actor, action, detail, timestamp) in Postgres — the 21 CFR 11 pattern.
- **Retrieval evals in CI**: a golden question set gates every change with hit-rate@k; retrieval quality below 60% fails the build.
- **Grounded answers with citations**: the LLM answers only from retrieved context and must cite doc IDs; if the context doesn't contain the answer, it says so.

## Quickstart

**Prerequisites:** Docker + Docker Compose (or, for the no-Docker lane below, Python 3.10+ and a Postgres/pgvector container).

```bash
docker compose up --build
```

The default `extractive` backend needs no API key and no model download — the demo runs offline out of the box. The optional sentence-transformers embedding backend downloads a ~90 MB model on first ingest (see below).

Then seed the index and ask a question:

```bash
# Generate + ingest 40 synthetic studies (validate → scrub → chunk → embed)
curl -X POST localhost:8000/ingest -H "Content-Type: application/json" -d '{"n_docs": 40}'

# Ask
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Does PRP injection help knee osteoarthritis?"}'
```

```json
{
  "question": "Does PRP injection help knee osteoarthritis?",
  "answer": "Most relevant evidence found:\n- [SYN-007] Platelet-rich plasma (PRP) injection for knee osteoarthritis: ...",
  "citations": ["SYN-007", "SYN-019", "SYN-031"],
  "backend": "extractive",
  "passages": [{"doc_id": "SYN-007", "title": "...", "score": 0.83}]
}
```

Interactive docs: **http://localhost:8000/docs**

### Optional: real LLM answers via Ollama

The default `extractive` mode needs no LLM — instant demo. For generated answers:

```bash
ollama pull llama3.2:3b && ollama serve
GENERATION_BACKEND=ollama docker compose up --build
```

If Ollama is unreachable the API degrades gracefully back to extractive mode — a query never 500s.

## Without Docker

```bash
cp .env.example .env                          # DB connection + backend settings
pip install -e ".[dev]"
docker run -d -p 5432:5432 -e POSTGRES_DB=clinical_rag -e POSTGRES_USER=rag \
  -e POSTGRES_PASSWORD=rag pgvector/pgvector:pg16

python -m clinical_rag.synth_data --n 40      # generate corpus (seeded, reproducible)
python -m clinical_rag.ingest                 # validate → scrub → chunk → embed → index
python -m clinical_rag.eval                   # hit-rate@4 on the golden set
uvicorn clinical_rag.api:app --reload         # serve
```

## Tests & CI

```bash
EMBEDDING_BACKEND=hash pytest tests/ -v
```

Unit tests cover the data generator (reproducibility), PII scrubber, chunker (overlap invariants), validation gate, and embedding backends. CI runs two jobs: fast unit tests (no DB, dependency-free `hash` embedding backend) and a full **end-to-end integration job** against a real pgvector service — generate → ingest → retrieve → eval.

## Project structure

```
src/clinical_rag/
├── synth_data.py    # seeded synthetic clinical corpus generator (no real data, ever)
├── ingest.py        # pipeline: validate → scrub → chunk → embed → index (+ audit)
├── pii.py           # PII redaction gate
├── chunking.py      # sentence-aware chunking with overlap
├── embeddings.py    # sentence-transformers | hash backend (tests/CI)
├── db.py            # pgvector schema, HNSW search, audit log
├── rag.py           # retrieval + cited answers (extractive | Ollama)
├── eval.py          # golden-set hit-rate@k, gates CI
├── api.py           # FastAPI: /health /ingest /query
└── config.py        # 12-factor env config
```

## What the production version adds

This demo keeps the architecture; the production platform this is distilled from also has:

- **Per-site multi-tenancy** — isolated deployments per partner site with separate data boundaries (patient-data compliance), not just tenant IDs in rows.
- **Answer-faithfulness evals** — LLM-as-judge scoring on top of retrieval hit-rate, run nightly against a curated clinical QA set.
- **Document lineage** — every chunk traceable to source document, version, and ingestion job (ALCOA+).
- **Access control per collection** and human-review workflows for low-confidence answers.

## License

MIT — © Sam Kalaliya
