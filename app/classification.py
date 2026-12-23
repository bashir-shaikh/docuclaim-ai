from __future__ import annotations
import re

DOCUMENT_LABELS = {
    "claim_form": "Claim form",
    "id_proof": "ID proof",
    "policy_copy": "Policy copy",
    "hospital_bill": "Hospital bill",
    "garage_bill": "Garage bill",
    "discharge_summary": "Discharge summary",
    "repair_estimate": "Repair estimate",
    "bank_details": "Bank details",
    "unknown": "Unknown",
}

# Transparent keyword scoring: explainable in interviews and easy to replace
# with a trained classifier when labelled real-world data is available.
SIGNALS: dict[str, list[tuple[str, int]]] = {
    "claim_form": [("claim form", 6), ("claim number", 3), ("claimant name", 3), ("incident date", 2), ("declaration", 1)],
    "id_proof": [("id proof", 6), ("identity card", 5), ("date of birth", 3), ("id number", 3), ("expiry date", 1)],
    "policy_copy": [("insurance policy", 6), ("policy copy", 6), ("policy number", 3), ("policy start", 3), ("sum insured", 3), ("premium", 1)],
    "hospital_bill": [("hospital bill", 7), ("hospital invoice", 7), ("patient name", 3), ("admission date", 2), ("total amount", 2)],
    "garage_bill": [("garage bill", 7), ("workshop invoice", 6), ("vehicle number", 3), ("repair charges", 3), ("total amount", 2)],
    "discharge_summary": [("discharge summary", 7), ("discharge date", 4), ("diagnosis", 3), ("treating doctor", 2)],
    "repair_estimate": [("repair estimate", 7), ("estimated cost", 4), ("vehicle number", 3), ("parts estimate", 3)],
    "bank_details": [("bank details", 7), ("account number", 5), ("ifsc", 4), ("account holder", 4), ("cancelled cheque", 4)],
}

def classify_document(text: str, filename: str = "") -> tuple[str, float, list[str]]:
    haystack = f"{filename}\n{text}".lower()
    scores: dict[str, int] = {}
    evidence: dict[str, list[str]] = {}
    for doc_type, signals in SIGNALS.items():
        score = 0
        hits: list[str] = []
        for phrase, weight in signals:
            if phrase in haystack:
                score += weight
                hits.append(phrase)
        scores[doc_type] = score
        evidence[doc_type] = hits
    best = max(scores, key=scores.get) if scores else "unknown"
    best_score = scores.get(best, 0)
    second = sorted(scores.values(), reverse=True)[1] if len(scores) > 1 else 0
    if best_score < 4:
        return "unknown", round(min(0.45, 0.2 + best_score * 0.05), 2), evidence.get(best, [])
    confidence = min(0.98, 0.58 + best_score * 0.035 + max(0, best_score - second) * 0.02)
    return best, round(confidence, 2), evidence[best]
