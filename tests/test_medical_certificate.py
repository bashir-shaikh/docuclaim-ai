"""Synthetic disability/medical-certificate and report-layout regressions.

All names/numbers below are fictional fixtures created for these tests.
"""
import hashlib
import io

from pypdf import PdfReader

from app.classification import classify_document
from app.extraction import RawDocument
from app.reports import report_pdf
from app.verification import analyze_documents

CERT_TEXT = """Disability Certificate
Certificate Holder: Aarav Sharma
Certificate Number: CERT20260001
Date of Issue: 12/01/2026
Issuing Authority: City Medical Board
Type of Disability: Locomotor
Disability Percentage: 40%
Valid Upto: 12/01/2031"""


def raw_doc(text, filename="medical-scan.jpg", method="rapidocr_onnx_ocr"):
    return RawDocument(
        filename, [text], method, hashlib.sha256(text.encode()).hexdigest(),
        {"ocr_mean_confidence": 0.95} if "ocr" in method else {},
    )


def test_disability_certificate_classification_and_fields():
    result = analyze_documents([raw_doc(CERT_TEXT)], "Uploaded claim folder", "upload")
    document = result["documents"][0]
    assert document["doc_type"] == "medical_certificate"
    assert document["doc_type_label"] == "Medical certificate"
    assert document["classification_confidence"] > 0.8
    assert "disability certificate" in document["classification_signals"]
    assert result["title"] == "Disability certificate verification"
    # A medical certificate satisfies the supporting-document group, but a
    # one-document folder is still honestly incomplete.
    assert "supporting_summary" not in result["summary"]["missing_groups"]
    assert result["status"] == "incomplete"
    assert result["readiness_score"] == 40

    fields = {f["name"]: f for f in result["fields"]}
    assert fields["certificate_holder_name"]["value"] == "Aarav Sharma"
    assert fields["certificate_number"]["value"] == "CER••••001"
    assert fields["certificate_number"]["display_value"] == "CER••••001"
    assert fields["certificate_issue_date"]["value"] == "2026-01-12"
    assert fields["issuing_authority"]["value"] == "City Medical Board"
    assert fields["disability_type"]["value"] == "Locomotor"
    assert fields["disability_percentage"]["value"] == "40%"
    assert fields["expiry_date"]["value"] == "2031-01-12"
    assert all(f["confidence"] > 0.8 for f in fields.values())
    assert all(f["evidence"]["snippet"] for f in fields.values())
    # Full certificate number must not leak through value/evidence/preview.
    assert "CERT20260001" not in str(result)
    assert any(c["title"] == "Certificate expiry" for c in result["checks"])


def test_filename_is_only_a_weak_classification_signal():
    # Filename alone never proves the document type.
    doc_type, confidence, signals = classify_document(
        "Some unreadable scan text", "disability-certificate-scan.jpg")
    assert doc_type == "unknown"
    assert confidence <= 0.45
    assert any("weak" in signal for signal in signals)

    # Filename plus a little supporting OCR text can classify, capped lower
    # than a text-proven classification and with the weak signal explained.
    doc_type, confidence, signals = classify_document(
        "Disability\nMedical Board", "disability-certificate-scan.jpg")
    assert doc_type == "medical_certificate"
    assert confidence <= 0.72
    assert any("filename:" in signal and "weak" in signal for signal in signals)


def test_certificate_sentence_and_next_line_layouts():
    sentence = """Medical Certificate
This is to certify that Ms. Meera Patel has 45 percent permanent disability.
Type of disability is Visual Impairment.
Certificate No. MED-2026-7788
Issued by District Medical Board on 3 February 2026."""
    result = analyze_documents([raw_doc(sentence)], "Uploaded claim folder", "upload")
    fields = {f["name"]: f["value"] for f in result["fields"]}
    assert result["documents"][0]["doc_type"] == "medical_certificate"
    assert fields["certificate_holder_name"] == "Meera Patel"
    assert fields["disability_percentage"] == "45%"
    assert fields["disability_type"] == "Visual Impairment"
    assert fields["certificate_number"] == "MED••••788"
    assert fields["issuing_authority"] == "District Medical Board"
    assert fields["certificate_issue_date"] == "2026-02-03"
    assert "MED-2026-7788" not in str(result)

    next_line = """Disability Certificate
Name of Person with Disability
Rohan Verma
Certificate Number
CERT99887766
Date of Issue
2026-02-04
Issuing Authority
City Medical Board
Disability Percentage
50%"""
    result = analyze_documents([raw_doc(next_line)], "Uploaded claim folder", "upload")
    fields = {f["name"]: f["value"] for f in result["fields"]}
    assert fields["certificate_holder_name"] == "Rohan Verma"
    assert fields["certificate_number"] == "CER••••766"
    assert fields["certificate_issue_date"] == "2026-02-04"
    assert fields["issuing_authority"] == "City Medical Board"
    assert fields["disability_percentage"] == "50%"


def test_person_with_disabilities_name_label_variant():
    text = """Certificate for Person with Disabilities
Name: Synthetic Person
UDID Number: UDID123456789
Date of Issue: 2026-01-12
Medical Board: City Medical Board
Disability: Locomotor
Percentage of Disability: 40"""
    result = analyze_documents([raw_doc(text)], "Uploaded claim folder", "upload")
    fields = {f["name"]: f["value"] for f in result["fields"]}
    assert result["documents"][0]["doc_type"] == "medical_certificate"
    assert fields["certificate_holder_name"] == "Synthetic Person"
    assert fields["certificate_number"] == "UDI••••789"
    assert fields["disability_type"] == "Locomotor"
    assert fields["disability_percentage"] == "40%"


def test_single_unknown_title_and_misleading_policy_expiry_title():
    unknown = analyze_documents(
        [raw_doc("Meeting notes about a synthetic process.")],
        "Policy expiry", "upload")
    assert unknown["documents"][0]["doc_type"] == "unknown"
    assert unknown["title"] == "Unknown document verification"

    # Even when a policy-expiry check passes, it must not become the title of
    # a single medical-certificate upload.
    cert = analyze_documents([raw_doc(CERT_TEXT)], "Policy expiry", "upload")
    assert cert["title"] == "Disability certificate verification"


def test_pdf_report_wraps_long_tables_and_keeps_text_readable():
    result = analyze_documents([raw_doc(CERT_TEXT)], "Uploaded claim folder", "upload")
    # Long unbroken filename/reason strings are the wrapping regression case.
    result["documents"][0]["filename"] = (
        "synthetic_medical_certificate_document_with_a_very_long_filename_2026.jpg")
    result["checks"].append({
        "id": "synthetic-check", "category": "synthetic", "title": "Long synthetic check",
        "status": "needs_review", "severity": "medium",
        "reason": "Reviewer should compare this deliberately long synthetic reason "
                  "against the original document before making any human decision.",
        "evidence": [], "resolved": False, "resolution_note": "",
    })
    pdf = report_pdf(result, [])
    assert pdf.startswith(b"%PDF")
    reader = PdfReader(io.BytesIO(pdf))
    text = " ".join("\n".join(page.extract_text() or "" for page in reader.pages).split())
    assert "Disability certificate verification" in text
    assert "Medical certificate" in text
    assert "Certificate holder" in text
    assert "CER" in text and "001" in text
    assert "CERT20260001" not in text
    assert "Verification checklist" in text
    assert "Discharge summary / repair estimate / medical certificate present" in text
    assert "Long synthetic check" in text
    assert "Page 1" in text
