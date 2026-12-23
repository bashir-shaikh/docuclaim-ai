"""Local OCR adapter.

Primary engine: RapidOCR (PP-OCR models on ONNX Runtime, CPU, models bundled
in the wheel — no API key, no cloud call, no model download at runtime).
Fallback engine: Tesseract via pytesseract, only if it happens to be installed
on the host. If neither is available the caller must flag the document for
human review; this module never invents text.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from typing import Any

OCR_ENABLED = os.getenv("DOCUCLAIM_OCR_ENABLED", "true").lower() not in {"0", "false", "no"}
OCR_THREADS = max(1, int(os.getenv("DOCUCLAIM_OCR_THREADS", "2")))

_engine: Any = None
_engine_lock = threading.Lock()
_engine_error: str | None = None


class OcrUnavailable(RuntimeError):
    """Raised when no local OCR engine can run; caller flags human review."""


@dataclass
class OcrLine:
    text: str
    confidence: float
    box: list[list[float]] = field(default_factory=list)


@dataclass
class OcrResult:
    text: str
    lines: list[OcrLine]
    engine: str
    elapsed_ms: float

    @property
    def mean_confidence(self) -> float:
        if not self.lines:
            return 0.0
        return round(sum(line.confidence for line in self.lines) / len(self.lines), 4)

    @property
    def min_confidence(self) -> float:
        if not self.lines:
            return 0.0
        return round(min(line.confidence for line in self.lines), 4)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def _rapidocr_installed() -> bool:
    return all(importlib.util.find_spec(pkg) is not None
               for pkg in ("rapidocr", "onnxruntime", "cv2", "numpy"))


def _tesseract_installed() -> bool:
    return bool(shutil.which("tesseract")) and importlib.util.find_spec("pytesseract") is not None


def ocr_status() -> dict[str, Any]:
    """Honest OCR availability for /api/health. Does not load the models."""
    rapid = _rapidocr_installed()
    tesseract = _tesseract_installed()
    if not OCR_ENABLED:
        engine, available = None, False
        note = "OCR disabled via DOCUCLAIM_OCR_ENABLED; images/scans are flagged for human review."
    elif rapid:
        engine, available = "rapidocr_onnx", True
        note = ("Local RapidOCR (PP-OCR ONNX models, CPU) runs on uploaded images and "
                "image-only PDF pages. No API key or cloud OCR is used.")
    elif tesseract:
        engine, available = "tesseract", True
        note = "Tesseract OCR fallback is installed on this host."
    else:
        engine, available = None, False
        note = ("No local OCR engine installed; image text is not extracted or invented. "
                "Images/scans are flagged for human review. Install requirements.txt to enable RapidOCR.")
    return {
        "available": available,
        "enabled": OCR_ENABLED,
        "engine": engine,
        "engine_loaded": _engine is not None,
        "rapidocr_package": _package_version("rapidocr") if rapid else None,
        "onnxruntime_package": _package_version("onnxruntime") if rapid else None,
        "tesseract_binary": bool(shutil.which("tesseract")),
        "threads": OCR_THREADS,
        "note": note,
    }


def _get_rapidocr() -> Any:
    global _engine, _engine_error
    if _engine is not None:
        return _engine
    with _engine_lock:
        if _engine is None:
            if _engine_error:
                raise OcrUnavailable(_engine_error)
            try:
                from rapidocr import RapidOCR

                _engine = RapidOCR(params={
                    "Global.log_level": "warning",
                    "Global.max_side_len": 2000,
                    "EngineConfig.onnxruntime.intra_op_num_threads": OCR_THREADS,
                    "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                })
            except Exception as exc:  # missing libs, model load failure, etc.
                _engine_error = f"RapidOCR failed to initialise: {type(exc).__name__}."
                raise OcrUnavailable(_engine_error) from exc
    return _engine


# OCR sometimes merges a two-word label ("AdmissionDate:"). Repair the known
# claim-document labels so field extraction still sees "Admission Date:".
_LABEL_REPAIRS = {
    "ClaimantName": "Claimant Name", "PatientName": "Patient Name",
    "InsuredName": "Insured Name", "PolicyNumber": "Policy Number",
    "ClaimNumber": "Claim Number", "IncidentDate": "Incident Date",
    "AdmissionDate": "Admission Date", "DischargeDate": "Discharge Date",
    "BillDate": "Bill Date", "InvoiceDate": "Invoice Date",
    "PolicyStartDate": "Policy Start Date", "PolicyEndDate": "Policy End Date",
    "ExpiryDate": "Expiry Date", "DateOfBirth": "Date of Birth",
    "DateofBirth": "Date of Birth", "ClaimAmount": "Claim Amount",
    "TotalAmount": "Total Amount", "BillAmount": "Bill Amount",
    "EstimatedCost": "Estimated Cost", "HospitalName": "Hospital Name",
    "GarageName": "Garage Name", "AccountHolder": "Account Holder",
    "AccountNumber": "Account Number", "IDNumber": "ID Number",
    "VehicleNumber": "Vehicle Number", "SumInsured": "Sum Insured",
}


def normalize_ocr_line(text: str) -> str:
    line = re.sub(r"\s+", " ", text).strip()
    for merged, repaired in _LABEL_REPAIRS.items():
        line = re.sub(rf"\b{merged}\b", repaired, line)
    # "Label : value" / "Label; value" -> "Label: value" for label lines.
    line = re.sub(r"^([A-Za-z][A-Za-z ]{2,30}?)\s*[;:]\s*", r"\1: ", line)
    return line


def _prepare_image(image: Any) -> Any:
    """Return an RGB numpy array, upscaling small scans for OCR accuracy."""
    import numpy as np
    from PIL import Image

    rgb = image.convert("RGB")
    width, height = rgb.size
    longest = max(width, height)
    if longest < 1400:
        scale = min(3.0, 1400 / max(longest, 1))
        rgb = rgb.resize((int(width * scale), int(height * scale)), Image.LANCZOS)
    return np.array(rgb)


def run_ocr(image: Any) -> OcrResult:
    """OCR a PIL image locally. Raises OcrUnavailable if no engine can run."""
    if not OCR_ENABLED:
        raise OcrUnavailable("OCR disabled via DOCUCLAIM_OCR_ENABLED.")
    started = time.perf_counter()
    if _rapidocr_installed():
        engine = _get_rapidocr()
        with _engine_lock:  # ONNX sessions are shared; serialise inference
            output = engine(_prepare_image(image))
        txts = list(getattr(output, "txts", None) or [])
        scores = list(getattr(output, "scores", None) or [])
        boxes = getattr(output, "boxes", None)
        lines: list[OcrLine] = []
        for index, text in enumerate(txts):
            confidence = float(scores[index]) if index < len(scores) else 0.0
            box: list[list[float]] = []
            if boxes is not None and index < len(boxes):
                box = [[round(float(x), 1), round(float(y), 1)] for x, y in boxes[index]]
            cleaned = normalize_ocr_line(str(text))
            if cleaned:
                lines.append(OcrLine(cleaned, round(confidence, 4), box))
        # Reading order: top-to-bottom, then left-to-right.
        lines.sort(key=lambda line: (min((p[1] for p in line.box), default=0),
                                     min((p[0] for p in line.box), default=0)))
        return OcrResult("\n".join(line.text for line in lines), lines,
                         "rapidocr_onnx", round((time.perf_counter() - started) * 1000, 1))
    if _tesseract_installed():
        import pytesseract

        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        lines = []
        for text, conf in zip(data.get("text", []), data.get("conf", [])):
            cleaned = normalize_ocr_line(str(text))
            try:
                confidence = max(0.0, float(conf)) / 100.0
            except (TypeError, ValueError):
                confidence = 0.0
            if cleaned:
                lines.append(OcrLine(cleaned, round(confidence, 4)))
        # Tesseract word boxes are not grouped into lines here; join words.
        text = normalize_ocr_line(" ".join(line.text for line in lines))
        return OcrResult(text, lines, "tesseract",
                         round((time.perf_counter() - started) * 1000, 1))
    raise OcrUnavailable("No local OCR engine installed (RapidOCR/Tesseract unavailable).")
