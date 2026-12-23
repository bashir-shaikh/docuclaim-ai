from __future__ import annotations

import hashlib
import re
import time
import uuid
from collections import Counter, defaultdict
from datetime import date
from typing import Any

from .classification import DOCUMENT_LABELS, classify_document
from .config import LOW_CONFIDENCE_THRESHOLD
from .extraction import RawDocument
from .fields import extract_fields, names_match, parse_amount, parse_date
from .security import mask_text

REQUIRED_GROUPS = [
    ("claim_form", ["claim_form"]),
    ("id_proof", ["id_proof"]),
    ("policy_copy", ["policy_copy"]),
    ("bill", ["hospital_bill", "garage_bill"]),
    ("supporting_summary", ["discharge_summary", "repair_estimate", "medical_certificate"]),
    ("bank_details", ["bank_details"]),
]
GROUP_LABELS = {
    "claim_form": "Claim form", "id_proof": "ID proof", "policy_copy": "Policy copy",
    "bill": "Hospital/garage bill",
    "supporting_summary": "Discharge summary / repair estimate / medical certificate",
    "bank_details": "Bank details",
}
REQUIRED_FIELDS = {
    "claim_form": ["claimant_name", "policy_number", "claim_number", "incident_date", "claim_amount"],
    "id_proof": ["claimant_name", "date_of_birth", "id_number", "expiry_date"],
    "policy_copy": ["claimant_name", "policy_number", "policy_start_date", "policy_end_date"],
    "hospital_bill": ["claimant_name", "bill_date", "bill_amount", "provider_name"],
    "garage_bill": ["claimant_name", "bill_date", "bill_amount", "provider_name"],
    "discharge_summary": ["claimant_name", "admission_date", "discharge_date", "provider_name"],
    "repair_estimate": ["claimant_name", "estimated_amount", "provider_name"],
    "medical_certificate": ["certificate_holder_name", "certificate_number",
                            "certificate_issue_date", "issuing_authority"],
    "bank_details": ["claimant_name", "account_number"],
}
TAMPER_PHRASES = ["edited copy", "photocopy of photocopy", "font mismatch", "overwritten", "correction fluid", "altered amount"]


def _check(category: str, title: str, status: str, reason: str, severity: str = "medium",
           evidence: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "id": uuid.uuid4().hex[:12], "category": category, "title": title, "status": status,
        "severity": severity, "reason": reason, "evidence": evidence or [],
        "resolved": False, "resolution_note": "",
    }


def _field_map(fields: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in fields:
        grouped[f["name"]].append(f)
    return grouped


def _evidence(fields: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"filename": f["evidence"]["filename"], "page": f["evidence"]["page"],
             "snippet": f["evidence"]["snippet"], "field": f["label"],
             "value": f["display_value"], "confidence": f["confidence"]} for f in fields]



GENERIC_TITLES = {"", "uploaded claim folder", "upload", "uploaded documents",
                  "claim folder", "document verification"}


def _derive_title(title: str, documents: list[dict[str, Any]],
                  fields: list[dict[str, Any]], checks: list[dict[str, Any]]) -> str:
    """Keep a meaningful user/sample title; replace generic or misleading ones.

    A check name such as "Policy expiry" is only a sensible folder title when
    that check actually failed. Otherwise a single uploaded document is titled
    after what it is (e.g. "Disability certificate verification"), and an
    unclassified upload is honestly titled "Unknown document verification".
    """
    normalized = re.sub(r"\s+", " ", (title or "").strip().lower())
    misleading_check_title = normalized in {"policy expiry", "id proof expiry", "certificate expiry"}
    if misleading_check_title:
        failed = {c["title"].lower() for c in checks if c["status"] == "fail"}
        if normalized in failed and len(documents) > 1:
            return title.strip()
    elif normalized not in GENERIC_TITLES:
        return title.strip()

    if len(documents) == 1:
        doc = documents[0]
        if doc["doc_type"] == "medical_certificate":
            signals = " ".join(doc.get("classification_signals", [])).lower()
            if "disability" in signals:
                return "Disability certificate verification"
            return "Medical certificate verification"
        if doc["doc_type"] == "unknown":
            return "Unknown document verification"
        return f"{doc['doc_type_label']} verification"

    holder = next((f["value"] for f in fields
                   if f["name"] in {"claimant_name", "certificate_holder_name"}), "")
    return f"{holder} claim verification" if holder else "Claim document verification"


def analyze_documents(raw_documents: list[RawDocument], title: str, source: str) -> dict[str, Any]:
    started = time.perf_counter()
    documents: list[dict[str, Any]] = []
    all_fields: list[dict[str, Any]] = []
    for raw in raw_documents:
        doc_id = uuid.uuid4().hex[:12]
        doc_type, confidence, signals = classify_document(raw.text, raw.filename)
        fields = extract_fields(raw, doc_id, doc_type)
        all_fields.extend(fields)
        documents.append({
            "id": doc_id, "filename": raw.filename, "doc_type": doc_type,
            "doc_type_label": DOCUMENT_LABELS[doc_type],
            "classification_confidence": confidence,
            "classification_signals": signals,
            "extraction_method": raw.extraction_method,
            "page_count": len(raw.pages), "sha256": raw.sha256,
            "metadata": raw.metadata, "warnings": raw.warnings,
            "text_preview": mask_text(raw.text.strip())[:1200],
            "field_ids": [f["id"] for f in fields],
        })

    checks: list[dict[str, Any]] = []
    types = [d["doc_type"] for d in documents]
    type_set = set(types)
    missing_groups: list[str] = []
    for group, options in REQUIRED_GROUPS:
        if any(option in type_set for option in options):
            checks.append(_check(f"required_{group}", f"{GROUP_LABELS[group]} present", "pass",
                                 "A matching document was classified in the folder.", "low"))
        else:
            missing_groups.append(group)
            checks.append(_check(f"missing_{group}", f"{GROUP_LABELS[group]} missing", "fail",
                                 "Required document group was not found. Request it before human decision.", "high"))

    # Missing fields per classified document.
    fields_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in all_fields:
        fields_by_doc[f["document_id"]].append(f)
    for doc in documents:
        required = REQUIRED_FIELDS.get(doc["doc_type"], [])
        present = {f["name"] for f in fields_by_doc[doc["id"]]}
        missing = [name for name in required if name not in present]
        if doc["doc_type"] == "unknown":
            checks.append(_check("unknown_document", f"Unknown document: {doc['filename']}", "needs_review",
                                 "Document type could not be classified confidently.", "medium"))
        elif missing:
            checks.append(_check("missing_fields", f"Missing fields in {doc['doc_type_label']}", "needs_review",
                                 "Missing: " + ", ".join(missing) + ".", "medium"))
        else:
            checks.append(_check("fields_complete", f"Key fields found in {doc['doc_type_label']}", "pass",
                                 "All expected key fields were extracted.", "low"))
        for warning in doc["warnings"]:
            checks.append(_check("extraction_warning", f"Extraction warning: {doc['filename']}", "needs_review", warning, "medium"))

    grouped = _field_map(all_fields)

    # Cross-document consistency.
    names = grouped.get("claimant_name", []) + grouped.get("certificate_holder_name", [])
    if len(names) >= 2:
        mismatch = any(not names_match(names[0]["value"], other["value"]) for other in names[1:])
        checks.append(_check("name_consistency", "Claimant name consistency",
                             "fail" if mismatch else "pass",
                             "Names differ across documents; reviewer must verify identity." if mismatch else "Names match across documents (middle-name omission allowed).",
                             "high" if mismatch else "low", _evidence(names)))
    for field, category, check_title in [
        ("date_of_birth", "dob_consistency", "Date of birth consistency"),
        ("policy_number", "policy_consistency", "Policy number consistency"),
        ("claim_number", "claim_number_consistency", "Claim number consistency"),
        ("account_number", "account_consistency", "Bank account consistency"),
    ]:
        values = grouped.get(field, [])
        unique = {str(v["value"]).upper() for v in values}
        if len(values) >= 2:
            checks.append(_check(category, check_title, "fail" if len(unique) > 1 else "pass",
                                 "Different values found across documents." if len(unique) > 1 else "Values match across documents.",
                                 "high" if len(unique) > 1 else "low", _evidence(values)))

    claim_amounts = grouped.get("claim_amount", [])
    bill_amounts = grouped.get("bill_amount", [])
    if claim_amounts and bill_amounts:
        claim_value = parse_amount(str(claim_amounts[0]["value"]))
        bill_value = parse_amount(str(bill_amounts[0]["value"]))
        if claim_value is not None and bill_value is not None:
            tolerance = max(1.0, bill_value * 0.01)
            mismatch = abs(claim_value - bill_value) > tolerance
            checks.append(_check("amount_consistency", "Claim amount vs bill amount",
                                 "fail" if mismatch else "pass",
                                 f"Claim amount {claim_value:.2f} differs from bill amount {bill_value:.2f} beyond 1% tolerance." if mismatch else "Claim and bill amounts match within 1% tolerance.",
                                 "high" if mismatch else "low", _evidence(claim_amounts + bill_amounts)))

    def first_date(field: str) -> date | None:
        values = grouped.get(field, [])
        return parse_date(str(values[0]["value"])) if values else None

    incident, policy_start, policy_end = first_date("incident_date"), first_date("policy_start_date"), first_date("policy_end_date")
    if incident and policy_start and policy_end:
        inside = policy_start <= incident <= policy_end
        checks.append(_check("policy_period", "Incident inside policy period", "pass" if inside else "fail",
                             "Incident date falls inside the policy period." if inside else "Incident date falls outside the policy period.",
                             "low" if inside else "high",
                             _evidence(grouped.get("incident_date", []) + grouped.get("policy_start_date", []) + grouped.get("policy_end_date", []))))
    admission, discharge = first_date("admission_date"), first_date("discharge_date")
    if admission and discharge:
        valid = admission <= discharge
        checks.append(_check("treatment_dates", "Admission/discharge date order", "pass" if valid else "fail",
                             "Admission is on or before discharge." if valid else "Discharge date is before admission date.",
                             "low" if valid else "high", _evidence(grouped.get("admission_date", []) + grouped.get("discharge_date", []))))

    reference_date = incident or date.today()
    for field, check_title in [("expiry_date", None), ("policy_end_date", "Policy expiry")]:
        expiry = first_date(field)
        if expiry:
            expired = expiry < reference_date
            if check_title is None:
                owner_types = {d["doc_type"] for d in documents
                               if d["id"] in {f["document_id"] for f in grouped.get(field, [])}}
                check_title = ("Certificate expiry" if "medical_certificate" in owner_types
                               else "ID proof expiry")
            checks.append(_check(f"{field}_check", check_title, "fail" if expired else "pass",
                                 f"Expired on {expiry.isoformat()} relative to claim reference date {reference_date.isoformat()}." if expired else f"Valid until {expiry.isoformat()}.",
                                 "high" if expired else "low", _evidence(grouped.get(field, []))))

    hashes = Counter(d["sha256"] for d in documents)
    duplicate_hashes = [h for h, count in hashes.items() if count > 1]
    if duplicate_hashes:
        dup_docs = [d["filename"] for d in documents if d["sha256"] in duplicate_hashes]
        checks.append(_check("duplicate_document", "Duplicate document files", "needs_review",
                             "Identical file hash found for: " + ", ".join(dup_docs) + ". Confirm this is intentional.", "medium"))
    duplicate_types = [t for t, count in Counter(types).items() if count > 1 and t != "unknown"]
    if duplicate_types and not duplicate_hashes:
        checks.append(_check("duplicate_type", "Multiple documents of same type", "needs_review",
                             "Multiple copies classified as: " + ", ".join(DOCUMENT_LABELS[t] for t in duplicate_types) + ".", "medium"))

    low_fields = [f for f in all_fields if f["confidence"] < LOW_CONFIDENCE_THRESHOLD]
    if low_fields:
        checks.append(_check("low_confidence_fields", "Low-confidence extracted fields", "needs_review",
                             f"{len(low_fields)} field(s) are below {LOW_CONFIDENCE_THRESHOLD:.0%} confidence and need human confirmation.",
                             "medium", _evidence(low_fields)))
    else:
        checks.append(_check("field_confidence", "Extracted field confidence", "pass",
                             "No extracted field is below the low-confidence threshold.", "low"))

    # Tamper-risk signals: explicitly risk signals, never proof of fraud.
    for raw, doc in zip(raw_documents, documents):
        lower = raw.text.lower()
        hits = [phrase for phrase in TAMPER_PHRASES if phrase in lower]
        if hits:
            checks.append(_check("tamper_risk_signal", f"Tamper-risk signal: {doc['filename']}", "needs_review",
                                 "Risk signal only, not proof: text contains " + ", ".join(hits) + ". Reviewer should inspect the original document.", "high"))
        producer = str(raw.metadata.get("Producer", "")).lower()
        if "editor" in producer or "photoshop" in producer:
            checks.append(_check("metadata_risk_signal", f"Metadata risk signal: {doc['filename']}", "needs_review",
                                 "Risk signal only, not proof: PDF producer metadata suggests an editor was used.", "medium"))
        subtotal = re.search(r"(?i)subtotal\s*:\s*([0-9,]+(?:\.[0-9]+)?)", raw.text)
        tax = re.search(r"(?i)(?:tax|gst)\s*:\s*([0-9,]+(?:\.[0-9]+)?)", raw.text)
        total = re.search(r"(?i)total amount\s*:\s*([0-9,]+(?:\.[0-9]+)?)", raw.text)
        if subtotal and tax and total:
            expected = parse_amount(subtotal.group(1)) + parse_amount(tax.group(1))  # type: ignore[operator]
            actual = parse_amount(total.group(1))
            if actual is not None and abs(expected - actual) > 1:
                checks.append(_check("amount_arithmetic", f"Bill arithmetic mismatch: {doc['filename']}", "fail",
                                     f"Subtotal + tax = {expected:.2f}, but total amount is {actual:.2f}.", "high"))

    fail_count = sum(1 for c in checks if c["status"] == "fail")
    review_count = sum(1 for c in checks if c["status"] == "needs_review")
    pass_count = sum(1 for c in checks if c["status"] == "pass")
    readiness = max(0, min(100, 100 - fail_count * 12 - review_count * 5))
    if fail_count >= 3 or any(c["category"] in {"tamper_risk_signal", "metadata_risk_signal"} for c in checks):
        risk = "high"
    elif fail_count or review_count:
        risk = "medium"
    else:
        risk = "low"
    status = "ready_for_human_decision" if fail_count == 0 and review_count == 0 else (
        "incomplete" if missing_groups else "needs_human_review")

    return {
        "id": uuid.uuid4().hex[:16],
        "title": _derive_title(title, documents, all_fields, checks),
        "source": source,
        "status": status,
        "readiness_score": readiness,
        "risk_level": risk,
        "summary": {
            "document_count": len(documents), "field_count": len(all_fields),
            "pass": pass_count, "fail": fail_count, "needs_review": review_count,
            "missing_groups": missing_groups,
            "low_confidence_fields": len(low_fields),
            "human_decision_required": True,
            "ai_decision": "none — DocuClaim prepares evidence; a human reviewer makes the final claim decision.",
        },
        "documents": documents,
        "fields": all_fields,
        "checks": checks,
        "reviewer_notes": [],
        "analysis_latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "folder_fingerprint": hashlib.sha256("".join(sorted(d["sha256"] for d in documents)).encode()).hexdigest()[:16],
    }
