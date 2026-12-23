from __future__ import annotations

import re
from pathlib import Path

DOCUMENT_LABELS = {
    "claim_form": "Claim form",
    "id_proof": "ID proof",
    "policy_copy": "Policy copy",
    "hospital_bill": "Hospital bill",
    "garage_bill": "Garage bill",
    "discharge_summary": "Discharge summary",
    "repair_estimate": "Repair estimate",
    "medical_certificate": "Medical certificate",
    "bank_details": "Bank details",
    "unknown": "Unknown",
}

# Transparent keyword scoring: explainable in interviews and easy to replace
# with a trained classifier when labelled real-world data is available.
# Scores below apply to OCR/embedded document text. A filename is deliberately
# only a weak hint (maximum +2, marked as such in the evidence): a file named
# like a certificate must not be classified as one without supporting text.
SIGNALS: dict[str, list[tuple[str, int]]] = {
    "claim_form": [("claim form", 6), ("claim number", 3), ("claimant name", 3), ("incident date", 2), ("declaration", 1)],
    "id_proof": [("id proof", 6), ("identity card", 5), ("date of birth", 3), ("id number", 3), ("expiry date", 1)],
    "policy_copy": [("insurance policy", 6), ("policy copy", 6), ("policy number", 3), ("policy start", 3), ("sum insured", 3), ("premium", 1)],
    "hospital_bill": [("hospital bill", 7), ("hospital invoice", 7), ("patient name", 3), ("admission date", 2), ("total amount", 2)],
    "garage_bill": [("garage bill", 7), ("workshop invoice", 6), ("vehicle number", 3), ("repair charges", 3), ("total amount", 2)],
    "discharge_summary": [("discharge summary", 7), ("discharge date", 4), ("diagnosis", 3), ("treating doctor", 2)],
    "repair_estimate": [("repair estimate", 7), ("estimated cost", 4), ("vehicle number", 3), ("parts estimate", 3)],
    "medical_certificate": [
        ("disability certificate", 8),
        ("certificate of disability", 8),
        ("medical certificate", 7),
        ("person with disability", 5),
        ("person with disabilities", 5),
        ("unique disability id", 6),
        ("udid", 4),
        ("benchmark disability", 5),
        ("percentage of disability", 5),
        ("disability percentage", 5),
        ("permanent disability", 4),
        ("locomotor disability", 4),
        ("type of disability", 4),
        ("medical board", 3),
        ("issuing authority", 2),
        ("certificate number", 2),
        ("certified that", 2),
        ("this is to certify", 2),
        ("disability", 3),
        ("certificate", 2),
    ],
    "bank_details": [("bank details", 7), ("account number", 5), ("ifsc", 4), ("account holder", 4), ("cancelled cheque", 4)],
}

FILENAME_MAX_SCORE = 2


def _normalize(value: str) -> str:
    """Lowercase and turn punctuation/underscores into spaces for matching."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value.lower())).strip()


def _contains(haystack: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", haystack) is not None


def classify_document(text: str, filename: str = "") -> tuple[str, float, list[str]]:
    text_haystack = _normalize(text)
    # Drop the extension so e.g. ".jpg" cannot contribute a signal.
    filename_haystack = _normalize(Path(filename).stem) if filename else ""

    scores: dict[str, int] = {}
    text_scores: dict[str, int] = {}
    evidence: dict[str, list[str]] = {}
    filename_used: dict[str, bool] = {}
    for doc_type, signals in SIGNALS.items():
        text_score = 0
        hits: list[str] = []
        for phrase, weight in signals:
            if _contains(text_haystack, phrase):
                text_score += weight
                hits.append(phrase)

        filename_score = 0
        for phrase, _weight in signals:
            if filename_haystack and _contains(filename_haystack, phrase):
                # Weak signal only, however specific the filename looks.
                filename_score = FILENAME_MAX_SCORE
                hits.append(f"filename: {phrase} (weak)")
                break

        text_scores[doc_type] = text_score
        scores[doc_type] = text_score + filename_score
        evidence[doc_type] = hits
        filename_used[doc_type] = bool(filename_score)

    best = max(scores, key=scores.get) if scores else "unknown"
    best_score = scores.get(best, 0)
    second = sorted(scores.values(), reverse=True)[1] if len(scores) > 1 else 0
    # Require real document text: filename alone (max +2) stays Unknown, and
    # a single weak text hint plus filename is still not enough on its own
    # unless the combined evidence reaches the normal threshold.
    if best_score < 4 or text_scores.get(best, 0) < 2:
        return "unknown", round(min(0.45, 0.2 + best_score * 0.05), 2), evidence.get(best, [])
    confidence = min(0.98, 0.58 + best_score * 0.035 + max(0, best_score - second) * 0.02)
    if filename_used.get(best):
        # The filename helped, so do not present this as text-proven.
        confidence = min(confidence, 0.72)
    return best, round(confidence, 2), evidence[best]
