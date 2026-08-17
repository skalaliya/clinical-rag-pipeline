"""Retrieval evaluation harness.

A golden set of questions with known-relevant document IDs (derivable because
the corpus is generated with a fixed seed). Reports hit-rate@k — the metric
that gates changes to chunking/embedding config in CI.

Run:  python -m clinical_rag.eval
"""

from __future__ import annotations

from .embeddings import Embedder
from .rag import retrieve
from .synth_data import generate_corpus


def build_golden_set(n_docs: int = 40, seed: int = 42, n_questions: int = 10) -> list[dict]:
    """Derive question → expected-doc pairs straight from the generated corpus."""
    corpus = generate_corpus(n_docs, seed)
    golden = []
    for doc in corpus[:n_questions]:
        golden.append(
            {
                "question": f"What did the study on {doc['intervention']} for {doc['condition']} conclude?",
                "expected_doc": doc["doc_id"],
            }
        )
    return golden


def hit_rate_at_k(golden: list[dict], embedder: Embedder | None = None, k: int = 4) -> float:
    embedder = embedder or Embedder()
    hits = 0
    for item in golden:
        results = retrieve(item["question"], embedder, top_k=k)
        retrieved_ids = {r["doc_id"] for r in results}
        if item["expected_doc"] in retrieved_ids:
            hits += 1
    return hits / len(golden) if golden else 0.0


def main() -> None:
    golden = build_golden_set()
    score = hit_rate_at_k(golden)
    print(f"hit-rate@4 over {len(golden)} golden questions: {score:.0%}")
    if score < 0.6:
        raise SystemExit("Retrieval quality below threshold (60%) — failing.")


if __name__ == "__main__":
    main()
