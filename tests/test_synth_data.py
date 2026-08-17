from clinical_rag.synth_data import generate_corpus


def test_corpus_is_reproducible():
    a = generate_corpus(10, seed=42)
    b = generate_corpus(10, seed=42)
    assert a == b


def test_different_seed_differs():
    assert generate_corpus(10, seed=1) != generate_corpus(10, seed=2)


def test_corpus_shape():
    corpus = generate_corpus(5)
    assert len(corpus) == 5
    for doc in corpus:
        assert {"doc_id", "title", "body", "condition", "intervention"} <= doc.keys()
        assert len(doc["body"]) > 100
        assert doc["doc_id"].startswith("SYN-")
