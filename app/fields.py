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
    "certificate_holder_name": "Certificate holder / patient name",
    "certificate_number": "Certificate number",
    "certificate_issue_date": "Certificate issue date",
    "issuing_authority": "Issuing authority / hospital / doctor",
    "disability_percentage": "Disability percentage",
    "disability_type": "Disability type",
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
    ("expiry_date", [r"expiry date", r"expires on", r"valid up ?to", r"valid till", r"valid until"]),
    ("claim_amount", [r"claim amount", r"amount claimed"]),
    ("bill_amount", [r"total amount", r"bill amount", r"amount payable"]),
    ("estimated_amount", [r"estimated cost", r"estimate amount", r"estimated amount"]),
    ("provider_name", [r"hospital name", r"garage name", r"provider name", r"workshop name"]),
    ("account_number", [r"account number", r"account no\.?"]),
    ("id_number", [r"id number", r"identity number"]),
    ("vehicle_number", [r"vehicle number", r"registration number"]),
    ("certificate_holder_name", [
        r"certificate holder(?: name)?", r"holder name",
        r"name of (?:the )?(?:person with disability|patient|certificate holder)",
        r"person with disability", r"patient name", r"beneficiary name", r"name",
    ]),
    ("certificate_number", [
        r"certificate number", r"certificate no\.?", r"certificate id",
        r"udid number", r"udid no\.?", r"registration number", r"registration no\.?",
    ]),
    ("certificate_issue_date", [
        r"certificate issue date", r"date of issue", r"issue date",
        r"issued on", r"certificate date", r"dated",
    ]),
    ("issuing_authority", [
        r"issuing authority", r"issued by", r"medical board",
        r"certifying (?:authority|doctor|medical officer)",
        r"issuing (?:doctor|medical officer)", r"doctor name",
        r"medical officer", r"hospital name",
    ]),
    ("disability_percentage", [
        r"percentage of disability", r"disability percentage",
        r"benchmark disability", r"disability",
    ]),
    ("disability_type", [
        r"type of disability", r"disability type",
        r"nature of disability", r"category of disability", r"disability",
    ]),
]

DATE_FIELDS = {k for k in FIELD_LABELS if k.endswith("_date") or k == "date_of_birth"}
# Labels that may appear without a colon in certificate layouts.
NO_COLON_FIELDS = {"certificate_number", "certificate_issue_date", "disability_percentage"}
AMOUNT_FIELDS = {"claim_amount", "bill_amount", "estimated_amount"}


def parse_date(value: str) -> date | None:
    value = value.strip().strip(".,;")
    value = re.sub(r"\s*([-\/\.])\s*", r"\1", value)  # OCR may space date separators
    value = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", value, flags=re.I)
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d %b %Y",
                "%d %B %Y", "%d %b, %Y", "%d %B, %Y", "%m/%d/%Y"):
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
    if field in {"policy_number", "claim_number", "vehicle_number", "certificate_number"}:
        return re.sub(r"\s+", "", value).strip(".,;").upper()
    if field == "disability_percentage":
        match = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)?", value, flags=re.I)
        if match:
            number = float(match.group(1))
            return f"{number:g}%"
        return value
    if field in {"claimant_name", "provider_name", "certificate_holder_name", "issuing_authority"} and " " not in value:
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
    if field in {"claimant_name", "certificate_holder_name"} and len(value.split()) < 2:
        confidence -= 0.18
    if field == "disability_percentage":
        match = re.search(r"(\d+(?:\.\d+)?)", value)
        if not match or not 0 <= float(match.group(1)) <= 100:
            confidence -= 0.34
    if "?" in raw or "*" in raw:
        confidence -= 0.22
    return round(max(0.2, min(0.98, confidence)), 2)



# Certificate layouts often use sentences instead of "Label: value" lines.
SENTENCE_PATTERNS: list[tuple[str, str]] = [
    ("certificate_holder_name",
     r"(?:this is to certify|certified) that\s+(?:mr|mrs|ms|miss|dr|shri|smt|kumari|master)\.?\s+"
     r"([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){1,3})"
     r"(?=\s*(?:,|son of|daughter of|aged|has\b|is\b|suffering|resident|$))"),
    ("certificate_holder_name",
     r"(?:name of (?:the )?(?:person with disability|patient|certificate holder)|"
     r"certificate holder|patient name)\s+is\s+"
     r"([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){1,3})"
     r"(?=\s*(?:,|son of|daughter of|aged|has\b|is\b|$))"),
    ("certificate_number",
     r"certificate\s*(?:number|no\.?|id)\s*(?:is|:|-)?\s*([A-Za-z0-9][A-Za-z0-9\-/]{4,})"),
    ("certificate_issue_date",
     r"(?:issued on|date of issue(?: is)?|issue date(?: is)?)\s*[:\-]?\s*"
     r"(\d{1,2}(?:st|nd|rd|th)?[\s\-/.][A-Za-z0-9]{2,}[\s\-/.]\d{2,4}|\d{4}-\d{2}-\d{2})"),
    ("certificate_issue_date",
     r"issued by\s+.+?\s+on\s+(\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+\s+\d{4}|"
     r"\d{1,2}[\-/\.]\d{1,2}[\-/\.]\d{2,4}|\d{4}-\d{2}-\d{2})"),
    ("issuing_authority",
     r"issued by\s+(.+?)(?=\s+on\s+\d|\s*[,.;]|$)"),
    ("disability_percentage",
     r"(?:disability(?: percentage)?(?: of)?|benchmark disability(?: of)?)\s*[:\-]?\s*"
     r"(\d+(?:\.\d+)?\s*(?:%|percent|per cent))"),
    ("disability_percentage",
     r"(\d+(?:\.\d+)?\s*(?:%|percent|per cent))\s+(?:permanent\s+)?(?:benchmark\s+)?disability"),
    ("disability_type",
     r"(?:type|nature|category) of disability\s*(?:is|:|-)\s*([A-Za-z][A-Za-z /&-]{2,60})"),
]


def _valid_value(field: str, raw: str) -> bool:
    value = raw.strip()
    if not value:
        return False
    if field == "disability_percentage":
        return re.search(r"\d", value) is not None
    if field == "disability_type":
        # "Disability: 40%" is a percentage, not a type.
        return re.match(r"(?i)[a-z]", value) is not None and "%" not in value
    if field in {"certificate_holder_name", "claimant_name"}:
        return re.search(r"[A-Za-z]", value) is not None and not re.search(r"\d{4}", value)
    return True


def extract_fields(doc: RawDocument, document_id: str, doc_type: str = "") -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(field: str, raw: str, evidence_line: str, page_number: int) -> None:
        if field in seen or not _valid_value(field, raw):
            return
        raw = raw.strip().strip(".,;")
        value = _clean_value(field, raw)
        confidence = _confidence(field, raw, value, doc.extraction_method, evidence_line,
                                 doc.metadata.get("ocr_mean_confidence"))
        stored_value = (mask_value(field, value)
                        if field in {"account_number", "id_number", "certificate_number"} else value)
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
                "snippet": mask_text(evidence_line)[:240],
                **({"ocr_mean_confidence": doc.metadata["ocr_mean_confidence"]}
                   if "ocr_mean_confidence" in doc.metadata else {}),
            },
            "corrected_value": None,
            "reviewer_note": "",
        })
        seen.add(field)

    for page_number, page in enumerate(doc.pages, start=1):
        lines = [line.strip() for line in page.splitlines()]
        for index, stripped in enumerate(lines):
            if not stripped:
                continue
            for field, labels in PATTERNS:
                if field in seen:
                    continue
                if doc_type == "medical_certificate" and field in {"claimant_name", "provider_name", "vehicle_number"}:
                    continue  # holder/authority fields below are the precise labels
                if doc_type not in {"", "medical_certificate", "unknown"} and field in {
                        "certificate_holder_name", "certificate_number",
                        "certificate_issue_date", "issuing_authority",
                        "disability_percentage", "disability_type"}:
                    continue
                for label in labels:
                    match = re.match(rf"(?i){label}\s*:\s*(.+)$", stripped)
                    if not match and field in NO_COLON_FIELDS:
                        match = re.match(rf"(?i){label}\s*[-–]\s*(.+)$", stripped) or \
                            re.match(rf"(?i){label}\s+(.+)$", stripped)
                    if match:
                        add(field, match.group(1), stripped, page_number)
                        break
                    # OCR/layout variant: label on one line, value on the next.
                    if re.fullmatch(rf"(?i){label}\s*:?", stripped):
                        following = next((line for line in lines[index + 1:] if line), "")
                        if following and ":" not in following:
                            add(field, following, f"{stripped}: {following}", page_number)
                            break
            for field, pattern in SENTENCE_PATTERNS:
                if field in seen:
                    continue
                if doc_type not in {"", "medical_certificate", "unknown"}:
                    continue
                match = re.search(pattern, stripped, flags=re.I)
                if match:
                    add(field, match.group(1), stripped, page_number)
    return fields

