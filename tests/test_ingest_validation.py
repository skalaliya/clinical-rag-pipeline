from clinical_rag.ingest import validate


def test_valid_doc_passes():
    doc = {"doc_id": "SYN-001", "title": "T", "body": "x" * 200}
    assert validate(doc) is None


def test_missing_fields_rejected():
    assert "missing fields" in validate({"doc_id": "SYN-001"})


def test_empty_body_rejected():
    assert validate({"doc_id": "D", "title": "T", "body": "   "}) == "empty body"


def test_short_body_rejected():
    reason = validate({"doc_id": "D", "title": "T", "body": "too short"})
    assert "too short" in reason
