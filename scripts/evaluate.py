"""Evaluate DocuClaim on labelled synthetic claim folders.

The dataset is intentionally small and synthetic. Metrics demonstrate pipeline
behaviour and regression safety; they are not real-world insurance accuracy.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.extraction import RawDocument, extract_document, ocr_status  # noqa: E402
from app.sample_images import SYNTHETIC_IMAGE_DOCS, make_document_image, make_scanned_pdf  # noqa: E402
from app.verification import analyze_documents  # noqa: E402

INCONSISTENCY_CATEGORIES = {
    "name_consistency", "dob_consistency", "policy_consistency", "claim_number_consistency",
    "account_consistency", "amount_consistency", "policy_period", "treatment_dates",
    "amount_arithmetic", "expiry_date_check", "policy_end_date_check",
}


def doc(filename: str, text: str) -> RawDocument:
    return RawDocument(filename, [text], "pdf_embedded_text", hashlib.sha256(text.encode()).hexdigest())


def make_case(index: int, kind: str) -> tuple[list[RawDocument], dict]:
    today = date.today()
    incident = today - timedelta(days=15 + index)
    name = f"Synthetic Person{index}"
    policy = f"POL{100000 + index}"
    amount = 30000 + index * 1000
    docs = {
        "claim_form": doc("claim.pdf", f"""Insurance Claim Form
Claimant Name: {name}
Policy Number: {policy}
Claim Number: CLM{index}
Incident Date: {incident.isoformat()}
Claim Amount: {amount:.2f}
Declaration: synthetic"""),
        "id_proof": doc("id.pdf", f"""ID Proof
Name: {name}
Date of Birth: 1997-01-{(index % 27) + 1:02d}
ID Number: 1111 2222 {3000 + index}
Expiry Date: {(today + timedelta(days=700)).isoformat()}"""),
        "policy_copy": doc("policy.pdf", f"""Insurance Policy Copy
Insured Name: {name}
Policy Number: {policy}
Policy Start Date: {(today - timedelta(days=200)).isoformat()}
Policy End Date: {(today + timedelta(days=100)).isoformat()}
Sum Insured: 500000.00"""),
        "hospital_bill": doc("bill.pdf", f"""Hospital Bill
Patient Name: {name}
Hospital Name: Synthetic Hospital
Admission Date: {incident.isoformat()}
Bill Date: {(incident + timedelta(days=2)).isoformat()}
Subtotal: {amount - 1000:.2f}
Tax: 1000.00
Total Amount: {amount:.2f}"""),
        "discharge_summary": doc("discharge.pdf", f"""Discharge Summary
Patient Name: {name}
Hospital Name: Synthetic Hospital
Admission Date: {incident.isoformat()}
Discharge Date: {(incident + timedelta(days=2)).isoformat()}
Diagnosis: synthetic"""),
        "bank_details": doc("bank.pdf", f"""Bank Details
Account Holder: {name}
Account Number: 5010000000{index:04d}
IFSC: SYNTH0001"""),
    }
    expected_fields = {
        "claimant_name": name, "policy_number": policy, "claim_number": f"CLM{index}",
        "claim_amount": f"{amount:.2f}", "bill_amount": f"{amount:.2f}",
    }
    missing: set[str] = set()
    inconsistencies: set[str] = set()

    if kind == "missing":
        docs.pop("policy_copy")
        docs.pop("bank_details")
        missing = {"policy_copy", "bank_details"}
    elif kind == "mismatch":
        docs["policy_copy"] = doc("policy.pdf", docs["policy_copy"].text.replace(policy, "POL999999").replace(name, "Different Person"))
        docs["claim_form"] = doc("claim.pdf", docs["claim_form"].text.replace(f"{amount:.2f}", f"{amount + 9000:.2f}"))
        expected_fields["claim_amount"] = f"{amount + 9000:.2f}"
        inconsistencies = {"name_consistency", "policy_consistency", "amount_consistency"}
    elif kind == "expired":
        docs["id_proof"] = doc("id.pdf", docs["id_proof"].text.replace(
            (today + timedelta(days=700)).isoformat(), (today - timedelta(days=60)).isoformat()))
        inconsistencies = {"expiry_date_check"}
    elif kind == "arithmetic":
        docs["hospital_bill"] = doc("bill.pdf", docs["hospital_bill"].text.replace(
            f"Total Amount: {amount:.2f}", f"Total Amount: {amount + 5000:.2f}"))
        expected_fields["bill_amount"] = f"{amount + 5000:.2f}"
        inconsistencies = {"amount_consistency", "amount_arithmetic"}

    # Format variations so evaluation is not only one exact template:
    # alternate labels, dd/mm/yyyy dates and comma-formatted amounts.
    if index % 2 == 0:
        claim_text = docs["claim_form"].text
        claim_text = claim_text.replace("Policy Number:", "Policy No.:", 1)
        claim_text = claim_text.replace(incident.isoformat(), incident.strftime("%d/%m/%Y"))
        for key in ("claim_amount",):
            raw_amount = expected_fields[key]
            claim_text = claim_text.replace(raw_amount, f"{float(raw_amount):,.2f}")
        docs["claim_form"] = doc("claim.pdf", claim_text)
        if "id_proof" in docs:
            docs["id_proof"] = doc("id.pdf", docs["id_proof"].text.replace("Date of Birth:", "DOB:"))
        if "hospital_bill" in docs:
            docs["hospital_bill"] = doc("bill.pdf", docs["hospital_bill"].text.replace("Bill Date:", "Invoice Date:"))
    expected_types = list(docs.keys())
    if kind == "clean" and index == 1:
        docs["unknown"] = doc("notes.pdf", "Meeting Notes\nDiscussed synthetic claim process.\nNo claim document fields here.")
        expected_types.append("unknown")

    return list(docs.values()), {
        "kind": kind,
        "expected_doc_types": expected_types,
        "expected_fields": expected_fields,
        "missing_groups": missing,
        "inconsistencies": inconsistencies,
    }


def precision_recall(tp: int, fp: int, fn: int) -> dict[str, float]:
    return {
        "precision": round(tp / (tp + fp), 4) if tp + fp else 1.0,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 1.0,
        "true_positive": tp, "false_positive": fp, "false_negative": fn,
    }



def evaluate_ocr() -> dict:
    """OCR metrics on locally generated synthetic image documents.

    Clean renders, degraded scans (rotated/blurred/low-contrast/JPEG) and one
    image-only scanned PDF. Small synthetic set: proves the OCR pipeline and
    regression behaviour, not real-world scan accuracy.
    """
    status = ocr_status()
    if not status["available"]:
        return {"available": False, "engine": None,
                "note": "No local OCR engine installed; OCR metrics not measured."}
    cases = []
    for spec in SYNTHETIC_IMAGE_DOCS:
        cases.append((spec, "clean", spec["filename"],
                      make_document_image(spec["title"], spec["lines"])))
        cases.append((spec, "degraded", spec["filename"].replace(".png", ".jpg"),
                      make_document_image(spec["title"], spec["lines"], degraded=True)))
    bill = SYNTHETIC_IMAGE_DOCS[2]
    cases.append((bill, "scanned_pdf", "hospital-bill-scanned.pdf",
                  make_scanned_pdf(make_document_image(bill["title"], bill["lines"]))))

    doc_total = doc_correct = field_total = field_correct = 0
    confidences: list[float] = []
    latencies: list[float] = []
    per_variant: dict[str, dict[str, int]] = {}
    for spec, variant, filename, data in cases:
        started = time.perf_counter()
        raw = extract_document(filename, data)
        result = analyze_documents([raw], f"OCR evaluation {variant}", "evaluation")
        latencies.append((time.perf_counter() - started) * 1000)
        bucket = per_variant.setdefault(variant, {"documents": 0, "classification_correct": 0,
                                                  "fields": 0, "fields_correct": 0})
        bucket["documents"] += 1
        doc_total += 1
        correct = int(result["documents"][0]["doc_type"] == spec["expected_doc_type"])
        doc_correct += correct
        bucket["classification_correct"] += correct
        values = {f["name"]: str(f["value"]) for f in result["fields"]}
        for name, expected in spec["expected_fields"].items():
            field_total += 1
            bucket["fields"] += 1
            hit = int(values.get(name) == expected)
            field_correct += hit
            bucket["fields_correct"] += hit
        if raw.metadata.get("ocr_mean_confidence"):
            confidences.append(raw.metadata["ocr_mean_confidence"])
    return {
        "available": True,
        "engine": status["engine"],
        "dataset": (f"{doc_total} synthetic image documents ({len(SYNTHETIC_IMAGE_DOCS)} clean renders, "
                    f"{len(SYNTHETIC_IMAGE_DOCS)} degraded scans, 1 image-only scanned PDF)"),
        "document_count": doc_total,
        "document_classification_accuracy": round(doc_correct / doc_total, 4),
        "field_extraction_accuracy": round(field_correct / field_total, 4),
        "field_checks": field_total,
        "mean_ocr_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
        "average_latency_ms_per_document": round(sum(latencies) / len(latencies), 1),
        "per_variant": per_variant,
        "limitations": "Synthetic rendered documents only (one font/layout family). Does not measure real insurer "
                       "scans, handwriting, stamps, skew beyond 1.5 degrees, or low-resolution phone photos.",
    }

def main() -> dict:
    kinds = ["clean", "missing", "mismatch", "expired", "arithmetic"]
    cases = [make_case(i, kind) for i, kind in enumerate(kinds * 4, start=1)]  # 20 folders
    doc_total = doc_correct = field_total = field_correct = 0
    missing_tp = missing_fp = missing_fn = 0
    inc_tp = inc_fp = inc_fn = 0
    review_cases = 0
    latencies: list[float] = []

    for docs, labels in cases:
        started = time.perf_counter()
        result = analyze_documents(docs, f"Evaluation {labels['kind']}", "evaluation")
        latencies.append((time.perf_counter() - started) * 1000)
        predicted_types = [d["doc_type"] for d in result["documents"]]
        for expected, predicted in zip(labels["expected_doc_types"], predicted_types):
            doc_total += 1
            doc_correct += int(expected == predicted)
        values: dict[str, set[str]] = {}
        for field in result["fields"]:
            values.setdefault(field["name"], set()).add(str(field["value"]))
        for field, expected in labels["expected_fields"].items():
            field_total += 1
            field_correct += int(expected in values.get(field, set()))

        predicted_missing = set(result["summary"]["missing_groups"])
        missing_tp += len(predicted_missing & labels["missing_groups"])
        missing_fp += len(predicted_missing - labels["missing_groups"])
        missing_fn += len(labels["missing_groups"] - predicted_missing)

        predicted_inc = {c["category"] for c in result["checks"]
                         if c["category"] in INCONSISTENCY_CATEGORIES and c["status"] == "fail"}
        inc_tp += len(predicted_inc & labels["inconsistencies"])
        inc_fp += len(predicted_inc - labels["inconsistencies"])
        inc_fn += len(labels["inconsistencies"] - predicted_inc)
        review_cases += int(result["status"] != "ready_for_human_decision")

    results = {
        "dataset": "20 labelled synthetic claim folders (clean, missing, mismatch, expired, arithmetic; 4 each)",
        "document_count": doc_total,
        "document_classification_accuracy": round(doc_correct / doc_total, 4),
        "field_extraction_accuracy": round(field_correct / field_total, 4),
        "field_checks": field_total,
        "missing_detection": precision_recall(missing_tp, missing_fp, missing_fn),
        "inconsistency_detection": precision_recall(inc_tp, inc_fp, inc_fn),
        "human_review_rate": round(review_cases / len(cases), 4),
        "average_latency_ms": round(sum(latencies) / len(latencies), 2),
        "ocr": evaluate_ocr(),
        "limitations": "Synthetic documents only: embedded-text PDFs plus rendered image scans. Does not measure "
                       "real insurer layouts/scans, handwriting, or fraud-detection accuracy.",
    }
    output = ROOT / "docs" / "evaluation-results.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
