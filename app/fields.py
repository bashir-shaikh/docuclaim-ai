from __future__ import annotations

import re
import uuid
from datetime import date, datetime
from typing import Any

from .config import LOW_CONFIDENCE_THRESHOLD
from .extraction import RawDocument
from .security import mask_text, mask_value

FIELD_LABELS = {
    "claimant_name": "Claimant name",
    "date_of_birth": "Date of birth",
    "policy_number": "Policy number",
    "claim_number": "Claim number",
    "incident_date": "Incident date",
    "admission_date": "Admission date",
    "discharge_date": "Discharge date",
    "bill_date": "Bill date",
    "policy_start_date": "Policy start date",
    "policy_end_date": "Policy end date",
    "expiry_date": "Document expiry date",
    "claim_amount": "Claim amount",
    "bill_amount": "Bill amount",
    "estimated_amount": "Estimated amount",
    "provider_name": "Hospital / garage",
    "account_number": "Bank account",
    "id_number": "ID number",
    "vehicle_number": "Vehicle number",
}

PATTERNS: list[tuple[str, list[str]]] = [
    ("claimant_name", [r"claimant name", r"patient name", r"account holder", r"insured name", r"^name"]),
    ("date_of_birth", [r"date of birth", r"dob"]),
    ("policy_number", [r"policy number", r"policy no\.?"]),
    ("claim_number", [r"claim number", r"claim no\.?"]),
    ("incident_date", [r"incident date", r"date of incident"]),
    ("admission_date", [r"admission date", r"date of admission"]),
    ("discharge_date", [r"discharge date", r"date of discharge"]),
    ("bill_date", [r"bill date", r"invoice date"]),
    ("policy_start_date", [r"policy start(?: date)?", r"valid from"]),
    ("policy_end_date", [r"policy end(?: date)?", r"valid to", r"policy expiry"]),
    ("expiry_date", [r"expiry date", r"expires on"]),
    ("claim_amount", [r"claim amount", r"amount claimed"]),
    ("bill_amount", [r"total amount", r"bill amount", r"amount payable"]),
    ("estimated_amount", [r"estimated cost", r"estimate amount", r"estimated amount"]),
    ("provider_name", [r"hospital name", r"garage name", r"provider name", r"workshop name"]),
    ("account_number", [r"account number", r"account no\.?"]),
    ("id_number", [r"id number", r"identity number"]),
    ("vehicle_number", [r"vehicle number", r"registration number"]),
]

DATE_FIELDS = {k for k in FIELD_LABELS if k.endswith("_date") or k == "date_of_birth"}
AMOUNT_FIELDS = {"claim_amount", "bill_amount", "estimated_amount"}


def parse_date(value: str) -> date | None:
    value = value.strip().strip(".,;")
    value = re.sub(r"\s*([-\/])\s*", r"\1", value)  # OCR may space date separators
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d %B %Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def parse_amount(value: str) -> float | None:
    cleaned = re.sub(r"[^0-9.\-]", "", value.replace(",", ""))
    try:
        return float(cleaned)
    except ValueError:
        return None


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z ]", "", value.lower()).split()


def names_match(a: str, b: str) -> bool:
    aa, bb = normalize_name(a), normalize_name(b)
    if not aa or not bb:
        return False
    if aa == bb:
        return True
    # Allow middle-name omission, but require first + last token agreement.
    return aa[0] == bb[0] and aa[-1] == bb[-1]


def _clean_value(field: str, raw: str) -> str:
    value = raw.strip().strip(".,;")
    if field in DATE_FIELDS:
        parsed = parse_date(value)
        return parsed.isoformat() if parsed else value
    if field in AMOUNT_FIELDS:
        parsed = parse_amount(value)
        return f"{parsed:.2f}" if parsed is not None else value
    if field in {"policy_number", "claim_number", "vehicle_number"}:
        return re.sub(r"\s+", "", value).upper()
    if field in {"claimant_name", "provider_name"} and " " not in value:
        # OCR sometimes merges a name into one token ("AaravSharma").
        value = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value)
    return re.sub(r"\s+", " ", value)


def _confidence(field: str, raw: str, value: str, method: str, line: str,
                ocr_mean_confidence: float | None = None) -> float:
    if "ocr" in method:
        # Field confidence tracks measured OCR confidence, capped below
        # embedded-text confidence because OCR can misread characters.
        mean = ocr_mean_confidence if ocr_mean_confidence is not None else 0.8
        confidence = min(0.94, 0.45 + 0.5 * mean)
    elif method == "pdf_embedded_text":
        confidence = 0.9
    else:
        confidence = 0.78
    lower = line.lower()
    if any(word in lower for word in ("approx", "smudged", "unclear", "partially visible", "handwritten")):
        confidence -= 0.34
    if field in DATE_FIELDS and parse_date(raw) is None:
        confidence -= 0.3
    if field in AMOUNT_FIELDS and parse_amount(raw) is None:
        confidence -= 0.3
    if field == "claimant_name" and len(value.split()) < 2:
        confidence -= 0.18
    if "?" in raw or "*" in raw:
        confidence -= 0.22
    return round(max(0.2, min(0.98, confidence)), 2)


def extract_fields(doc: RawDocument, document_id: str) -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    seen: set[str] = set()
    for page_number, page in enumerate(doc.pages, start=1):
        for line in page.splitlines():
            stripped = line.strip()
            if not stripped or ":" not in stripped:
                continue
            for field, labels in PATTERNS:
                if field in seen:
                    continue
                for label in labels:
                    match = re.match(rf"(?i){label}\s*:\s*(.+)$", stripped)
                    if not match:
                        continue
                    raw = match.group(1).strip()
                    value = _clean_value(field, raw)
                    confidence = _confidence(field, raw, value, doc.extraction_method, stripped, doc.metadata.get("ocr_mean_confidence"))
                    stored_value = mask_value(field, value) if field in {"account_number", "id_number"} else value
                    fields.append({
                        "id": uuid.uuid4().hex[:12],
                        "document_id": document_id,
                        "name": field,
                        "label": FIELD_LABELS[field],
                        "value": stored_value,
                        "display_value": mask_value(field, value),
                        "confidence": confidence,
                        "status": "needs_review" if confidence < LOW_CONFIDENCE_THRESHOLD else "pending",
                        "evidence": {
                            "filename": doc.filename,
                            "page": page_number,
                            "snippet": mask_text(stripped)[:240],
                            **({"ocr_mean_confidence": doc.metadata["ocr_mean_confidence"]}
                               if "ocr_mean_confidence" in doc.metadata else {}),
                        },
                        "corrected_value": None,
                        "reviewer_note": "",
                    })
                    seen.add(field)
                    break
    return fields
