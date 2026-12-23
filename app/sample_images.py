"""Synthetic image-document fixtures for OCR tests/evaluation.

All people and numbers are fictional. Images are rendered locally with
Pillow's bundled font, so no system font or real document is needed.
"""
from __future__ import annotations

import io

# (title, lines, expected_doc_type, expected_fields)
SYNTHETIC_IMAGE_DOCS: list[dict] = [
    {
        "id": "claim_form",
        "filename": "claim-form-scan.png",
        "title": "Insurance Claim Form",
        "lines": [
            "Claimant Name: Aarav Sharma",
            "Policy Number: POL123456789",
            "Claim Number: CLM20260001",
            "Incident Date: 2026-12-01",
            "Claim Amount: 48500.00",
        ],
        "expected_doc_type": "claim_form",
        "expected_fields": {
            "claimant_name": "Aarav Sharma",
            "policy_number": "POL123456789",
            "claim_number": "CLM20260001",
            "incident_date": "2026-12-01",
            "claim_amount": "48500.00",
        },
    },
    {
        "id": "id_proof",
        "filename": "id-proof-scan.png",
        "title": "ID Proof",
        "lines": [
            "Name: Aarav Sharma",
            "Date of Birth: 1998-04-12",
            "ID Number: 1234 5678 9012",
            "Expiry Date: 2030-01-15",
        ],
        "expected_doc_type": "id_proof",
        "expected_fields": {
            "claimant_name": "Aarav Sharma",
            "date_of_birth": "1998-04-12",
            "expiry_date": "2030-01-15",
        },
    },
    {
        "id": "hospital_bill",
        "filename": "hospital-bill-scan.png",
        "title": "Hospital Bill",
        "lines": [
            "Patient Name: Aarav Sharma",
            "Hospital Name: City Care Hospital",
            "Admission Date: 2026-12-02",
            "Bill Date: 2026-12-05",
            "Total Amount: 48500.00",
        ],
        "expected_doc_type": "hospital_bill",
        "expected_fields": {
            "claimant_name": "Aarav Sharma",
            "provider_name": "City Care Hospital",
            "bill_date": "2026-12-05",
            "bill_amount": "48500.00",
        },
    },
    {
        "id": "medical_certificate",
        "filename": "medical-certificate-scan.png",
        "title": "Disability Certificate",
        "lines": [
            "Certificate Holder: Aarav Sharma",
            "Certificate Number: CERT20260001",
            "Date of Issue: 2026-01-12",
            "Issuing Authority: City Medical Board",
            "Type of Disability: Locomotor",
            "Disability Percentage: 40%",
        ],
        "expected_doc_type": "medical_certificate",
        "expected_fields": {
            "certificate_holder_name": "Aarav Sharma",
            # Certificate numbers are stored/displayed masked.
            "certificate_number": "CER••••001",
            "certificate_issue_date": "2026-01-12",
            "issuing_authority": "City Medical Board",
            "disability_type": "Locomotor",
            "disability_percentage": "40%",
        },
    },
]


def make_document_image(title: str, lines: list[str], *, degraded: bool = False,
                        image_format: str = "PNG") -> bytes:
    """Render a synthetic document image. `degraded` simulates a poor scan:
    smaller, rotated, blurred, low-contrast and JPEG-compressed."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    width, height = 1400, 220 + len(lines) * 110
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.load_default(size=64)
    body_font = ImageFont.load_default(size=46)
    draw.text((70, 55), title, fill="black", font=title_font)
    draw.line([(70, 150), (width - 70, 150)], fill="black", width=3)
    y = 200
    for line in lines:
        draw.text((70, y), line, fill="black", font=body_font)
        y += 110
    draw.text((70, height - 70), "SYNTHETIC SAMPLE - fictional data",
              fill=(90, 90, 90), font=ImageFont.load_default(size=30))
    if degraded:
        image = image.resize((width // 2, height // 2), Image.LANCZOS)
        image = image.rotate(1.5, expand=True, fillcolor="white")
        image = image.filter(ImageFilter.GaussianBlur(radius=1.2))
        # Low contrast: pull pixels toward mid-grey.
        image = image.point(lambda p: int(p * 0.55 + 110))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=55)
        return buffer.getvalue()
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def make_scanned_pdf(image_bytes: bytes) -> bytes:
    """Wrap an image in a PDF with no embedded text (a scanned-page PDF)."""
    from PIL import Image
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    with Image.open(io.BytesIO(image_bytes)) as image:
        img_w, img_h = image.size
    page_w, page_h = A4
    scale = min((page_w - 72) / img_w, (page_h - 72) / img_h)
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setTitle("Synthetic scanned document")
    pdf.drawImage(ImageReader(io.BytesIO(image_bytes)), 36, page_h - 36 - img_h * scale,
                  width=img_w * scale, height=img_h * scale)
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()
