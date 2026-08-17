from clinical_rag.pii import scrub


def test_scrubs_email():
    result = scrub("Contact dr.jones@hospital.org for follow-up.")
    assert "dr.jones@hospital.org" not in result.text
    assert "[EMAIL-REDACTED]" in result.text
    assert result.redactions["EMAIL"] == 1


def test_scrubs_au_mobile():
    result = scrub("Patient mobile: 0450 011 140.")
    assert "0450 011 140" not in result.text
    assert "[PHONE-REDACTED]" in result.text


def test_scrubs_mrn():
    result = scrub("See MRN: 8837421 for history.")
    assert "8837421" not in result.text


def test_clean_text_untouched():
    text = "The intervention group showed improvement at six months."
    result = scrub(text)
    assert result.text == text
    assert result.clean
