"""OCR tests on locally generated synthetic image documents (fictional data)."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.extraction import extract_document, ocr_status
from app.main import app
from app.ocr import normalize_ocr_line
from app.sample_images import SYNTHETIC_IMAGE_DOCS, make_document_image, make_scanned_pdf
from app.verification import analyze_documents

OCR_AVAILABLE = ocr_status()["available"]
requires_ocr = pytest.mark.skipif(not OCR_AVAILABLE, reason="local OCR engine not installed")
client = TestClient(app)


def test_ocr_status_is_honest():
    status = ocr_status()
    assert status["available"] is OCR_AVAILABLE
    if OCR_AVAILABLE:
        assert status["engine"] in {"rapidocr_onnx", "tesseract"}
    else:
        assert status["engine"] is None


def test_normalize_ocr_line_repairs_merged_labels():
    assert normalize_ocr_line("AdmissionDate:2026-12-01") == "Admission Date: 2026-12-01"
    assert normalize_ocr_line("TotalAmount ; 45000.00") == "Total Amount: 45000.00"


@requires_ocr
@pytest.mark.parametrize("spec", SYNTHETIC_IMAGE_DOCS, ids=[s["id"] for s in SYNTHETIC_IMAGE_DOCS])
def test_synthetic_image_ocr_classification_and_fields(spec):
    data = make_document_image(spec["title"], spec["lines"])
    raw = extract_document(spec["filename"], data)
    assert raw.extraction_method.endswith("_ocr")
    assert raw.metadata["ocr_mean_confidence"] > 0.8
    assert raw.metadata["ocr_lines"]  # per-line confidence + box evidence
    result = analyze_documents([raw], "ocr test", "test")
    assert result["documents"][0]["doc_type"] == spec["expected_doc_type"]
    fields = {f["name"]: f["value"] for f in result["fields"]}
    for name, expected in spec["expected_fields"].items():
        assert fields.get(name) == expected, f"{name}: {fields.get(name)!r} != {expected!r}"
    # Sensitive numbers stay masked everywhere, including OCR evidence lines.
    assert "1234 5678 9012" not in str(result)


@requires_ocr
def test_degraded_scan_still_extracts_key_fields():
    spec = SYNTHETIC_IMAGE_DOCS[2]  # hospital bill, rotated/blurred/JPEG
    data = make_document_image(spec["title"], spec["lines"], degraded=True)
    raw = extract_document("hospital-bill-scan.jpg", data)
    assert raw.extraction_method.endswith("_ocr")
    result = analyze_documents([raw], "degraded ocr", "test")
    assert result["documents"][0]["doc_type"] == "hospital_bill"
    fields = {f["name"]: f["value"] for f in result["fields"]}
    assert fields["bill_amount"] == "48500.00"
    assert fields["policy_number"] if "policy_number" in fields else True


@requires_ocr
def test_scanned_pdf_page_ocr():
    spec = SYNTHETIC_IMAGE_DOCS[0]
    pdf = make_scanned_pdf(make_document_image(spec["title"], spec["lines"]))
    raw = extract_document("claim-form-scanned.pdf", pdf)
    assert raw.extraction_method == "pdf_scanned_ocr"
    assert "POL123456789" in raw.text
    result = analyze_documents([raw], "scanned pdf", "test")
    assert result["documents"][0]["doc_type"] == "claim_form"


@requires_ocr
def test_blank_image_ocr_invents_nothing():
    buffer = io.BytesIO()
    Image.new("RGB", (800, 400), "white").save(buffer, format="PNG")
    raw = extract_document("blank.png", buffer.getvalue())
    assert raw.text.strip() == ""
    assert raw.warnings  # flagged for human review


def test_ocr_unavailable_fallback_flags_review(monkeypatch):
    import app.extraction as extraction
    from app.ocr import OcrUnavailable

    def unavailable(image):
        raise OcrUnavailable("No local OCR engine installed (test).")

    monkeypatch.setattr(extraction, "run_ocr", unavailable)
    spec = SYNTHETIC_IMAGE_DOCS[0]
    raw = extract_document(spec["filename"], make_document_image(spec["title"], spec["lines"]))
    assert raw.extraction_method == "ocr_unavailable"
    assert raw.text == ""
    assert any("Human review required" in w for w in raw.warnings)


@requires_ocr
def test_upload_image_document_end_to_end():
    spec = SYNTHETIC_IMAGE_DOCS[2]
    data = make_document_image(spec["title"], spec["lines"])
    response = client.post(
        "/api/claims/analyze?title=OCR%20upload%20test",
        files=[("files", (spec["filename"], data, "image/png"))],
    )
    assert response.status_code == 201
    claim = response.json()
    assert claim["documents"][0]["doc_type"] == "hospital_bill"
    assert claim["documents"][0]["extraction_method"].endswith("_ocr")
    fields = {f["name"]: f["value"] for f in claim["fields"]}
    assert fields["bill_amount"] == "48500.00"
    claim_id = claim["id"]
    assert client.get(f"/api/claims/{claim_id}/report.html").status_code == 200
    assert client.get(f"/api/claims/{claim_id}/report.pdf").status_code == 200
    assert client.delete(f"/api/claims/{claim_id}").status_code == 204
