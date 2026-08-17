from clinical_rag.embeddings import Embedder


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def test_hash_backend_deterministic():
    e = Embedder(backend="hash", dim=64)
    assert e.embed_one("knee osteoarthritis") == e.embed_one("knee osteoarthritis")


def test_hash_backend_unit_norm():
    e = Embedder(backend="hash", dim=64)
    vec = e.embed_one("platelet rich plasma injection")
    assert abs(sum(v * v for v in vec) - 1.0) < 1e-6


def test_similar_texts_score_higher():
    e = Embedder(backend="hash", dim=256)
    q = e.embed_one("PRP injection for knee osteoarthritis")
    close = e.embed_one("knee osteoarthritis treated with PRP injection therapy")
    far = e.embed_one("quarterly financial revenue forecast spreadsheet")
    assert _cosine(q, close) > _cosine(q, far)
