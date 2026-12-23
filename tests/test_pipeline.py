from app.classification import classify_document
from app.extraction import extract_document, ocr_status
from app.samples import build_sample
from app.security import mask_text, safe_filename, validate_magic
from app.verification import analyze_documents


def analyze(sample):
    raw = [extract_document(name, data) for name, data in build_sample(sample)]
    return analyze_documents(raw, sample, "test")


def test_classification():
    doc_type, confidence, signals = classify_document("Hospital Bill\nPatient Name: A B\nTotal Amount: 100")
    assert doc_type == "hospital_bill"
    assert confidence > 0.7
    assert "hospital bill" in signals


def test_clean_sample_ready_and_masked():
    result = analyze("clean")
    assert result["status"] == "ready_for_human_decision"
    assert result["summary"]["missing_groups"] == []
    account = [f for f in result["fields"] if f["name"] == "account_number"][0]
    assert account["display_value"] == "••••7890"
    assert "50100234567890" not in str(result)


def test_missing_sample():
    result = analyze("missing")
    assert result["status"] == "incomplete"
    assert set(result["summary"]["missing_groups"]) == {"policy_copy", "bank_details"}


def test_mismatched_sample():
    result = analyze("mismatched")
    failed = {c["category"] for c in result["checks"] if c["status"] == "fail"}
    assert {"name_consistency", "policy_consistency", "amount_consistency"} <= failed


def test_risky_sample_signals():
    result = analyze("risky")
    categories = {c["category"] for c in result["checks"]}
    assert "duplicate_document" in categories
    assert "tamper_risk_signal" in categories
    assert "low_confidence_fields" in categories
    assert "amount_arithmetic" in categories
    assert result["risk_level"] == "high"


def test_security_helpers():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert "••••9012" in mask_text("ID 1234 5678 9012")
    assert validate_magic("x.pdf", b"%PDF-1.7")
    assert not validate_magic("x.pdf", b"not pdf")


def test_image_ocr_honesty():
    from PIL import Image
    import io
    buffer = io.BytesIO()
    Image.new("RGB", (100, 40), "white").save(buffer, format="PNG")
    raw = extract_document("scan.png", buffer.getvalue())
    if not ocr_status()["available"]:
        assert raw.extraction_method == "ocr_unavailable"
        assert raw.text == ""
        assert raw.warnings
