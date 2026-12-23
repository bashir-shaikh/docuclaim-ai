from __future__ import annotations

import io
from datetime import date, timedelta

SAMPLES = {
    "clean": ("Clean health claim", "Complete folder; names, policy, dates and amounts match."),
    "missing": ("Missing documents claim", "Policy copy and bank details are missing."),
    "mismatched": ("Mismatched documents claim", "Name, policy number and amount differ across documents."),
    "risky": ("Expired / tamper-risk claim", "Expired ID, duplicate bill, low-confidence field and arithmetic mismatch."),
}


def _pdf(title: str, lines: list[str], producer: str = "DocuClaim Synthetic Generator") -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setTitle(title)
    pdf.setProducer(producer)
    y = 800
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(48, y, title)
    y -= 34
    pdf.setFont("Helvetica", 11)
    for line in lines:
        pdf.drawString(48, y, line[:110])
        y -= 20
    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(48, 42, "SYNTHETIC SAMPLE - fictional person and numbers. Not a real document.")
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def build_sample(sample_id: str) -> list[tuple[str, bytes]]:
    if sample_id not in SAMPLES:
        raise KeyError(sample_id)
    today = date.today()
    incident = today - timedelta(days=20)
    admission = incident + timedelta(days=1)
    discharge = incident + timedelta(days=4)
    name = "Aarav Sharma"
    policy = "POL123456789"
    claim = "CLM20260001"
    amount = "48500.00"

    claim_lines = [
        "Insurance Claim Form", f"Claimant Name: {name}", f"Policy Number: {policy}",
        f"Claim Number: {claim}", f"Incident Date: {incident.isoformat()}",
        f"Claim Amount: {amount}", "Declaration: I confirm the attached documents are true copies.",
    ]
    id_lines = [
        "ID Proof - Synthetic Identity Card", f"Name: {name}", "Date of Birth: 1998-04-12",
        "ID Number: 1234 5678 9012", f"Expiry Date: {(today + timedelta(days=900)).isoformat()}",
    ]
    policy_lines = [
        "Insurance Policy Copy", f"Insured Name: {name}", f"Policy Number: {policy}",
        f"Policy Start Date: {(today - timedelta(days=300)).isoformat()}",
        f"Policy End Date: {(today + timedelta(days=65)).isoformat()}", "Sum Insured: 500000.00",
    ]
    bill_lines = [
        "Hospital Bill", f"Patient Name: {name}", "Hospital Name: City Care Hospital",
        f"Admission Date: {admission.isoformat()}", f"Bill Date: {discharge.isoformat()}",
        "Subtotal: 46000.00", "Tax: 2500.00", f"Total Amount: {amount}",
    ]
    discharge_lines = [
        "Discharge Summary", f"Patient Name: {name}", "Hospital Name: City Care Hospital",
        f"Admission Date: {admission.isoformat()}", f"Discharge Date: {discharge.isoformat()}",
        "Diagnosis: Synthetic sample diagnosis", "Treating Doctor: Dr Sample",
    ]
    bank_lines = [
        "Bank Details", f"Account Holder: {name}", "Account Number: 50100234567890", "IFSC: SYNTH0001234",
    ]

    if sample_id == "missing":
        docs = [("claim-form.pdf", claim_lines), ("id-proof.pdf", id_lines),
                ("hospital-bill.pdf", bill_lines), ("discharge-summary.pdf", discharge_lines)]
    elif sample_id == "mismatched":
        claim_lines = [line.replace(amount, "62000.00") for line in claim_lines]
        policy_lines = [line.replace(policy, "POL987654321").replace(name, "Aarav Verma") for line in policy_lines]
        docs = [("claim-form.pdf", claim_lines), ("id-proof.pdf", id_lines), ("policy-copy.pdf", policy_lines),
                ("hospital-bill.pdf", bill_lines), ("discharge-summary.pdf", discharge_lines), ("bank-details.pdf", bank_lines)]
    elif sample_id == "risky":
        id_lines = [line.replace((today + timedelta(days=900)).isoformat(), (today - timedelta(days=30)).isoformat()) for line in id_lines]
        bill_lines = [line.replace(amount, "51000.00") for line in bill_lines]
        bill_lines.append("Note: edited copy with font mismatch near total.")
        claim_lines = [line.replace(f"Claim Amount: {amount}", "Claim Amount: 48500.00 approx smudged") for line in claim_lines]
        bill_pdf = _pdf("Hospital Bill", bill_lines, producer="Sample PDF Editor")
        return [
            ("claim-form.pdf", _pdf("Insurance Claim Form", claim_lines)),
            ("id-proof.pdf", _pdf("ID Proof", id_lines)),
            ("policy-copy.pdf", _pdf("Insurance Policy Copy", policy_lines)),
            ("hospital-bill.pdf", bill_pdf),
            ("hospital-bill-copy.pdf", bill_pdf),
            ("discharge-summary.pdf", _pdf("Discharge Summary", discharge_lines)),
            ("bank-details.pdf", _pdf("Bank Details", bank_lines)),
        ]
    else:
        docs = [("claim-form.pdf", claim_lines), ("id-proof.pdf", id_lines), ("policy-copy.pdf", policy_lines),
                ("hospital-bill.pdf", bill_lines), ("discharge-summary.pdf", discharge_lines), ("bank-details.pdf", bank_lines)]
    return [(filename, _pdf(lines[0], lines)) for filename, lines in docs]
