"""Local OCR adapter, constrained for small free-tier instances.

Primary engine: RapidOCR (PP-OCR models on ONNX Runtime, CPU, models bundled
in the wheel — no API key, no cloud call, no model download at runtime).
Fallback engine: Tesseract via pytesseract, only if it happens to be installed
on the host. If neither is available the caller must flag the document for
human review; this module never invents text.

Free-tier safety (Render free is 512 MB RAM / 0.15 CPU and the live service
OOM-killed at >512 MB with the original settings):
- 1 OCR thread, 1280 px max side, angle classifier off, small det/rec batches.
- Images are downscaled before OCR; huge images are rejected for human review
  instead of being decoded into memory.
- RapidOCR runs IN-PROCESS by default: measured total process-tree peak on
  repeated uploads was ~455-467 MB in-process vs ~562-577 MB with a separate
  worker subprocess (web + worker duplicate Python/numpy/cv2/model memory),
  which OOM-killed the 512 MB instance a second time. The worker remains
  available via DOCUCLAIM_OCR_WORKER=true for larger hosts.
"""
from __future__ import annotations

import atexit
import ctypes
import gc
import importlib.metadata
import importlib.util
import multiprocessing as mp
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from typing import Any

# Keep BLAS/OpenMP thread pools from multiplying memory on tiny instances.
# Must be set before numpy/cv2/onnxruntime load in the worker process.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")


def _env_int(name: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(os.getenv(name, str(default)))))
    except (TypeError, ValueError):
        return default


OCR_ENABLED = os.getenv("DOCUCLAIM_OCR_ENABLED", "true").lower() not in {"0", "false", "no"}
OCR_THREADS = _env_int("DOCUCLAIM_OCR_THREADS", 1, 1, 4)
OCR_MAX_SIDE_LEN = _env_int("DOCUCLAIM_OCR_MAX_SIDE_LEN", 1280, 800, 1600)
OCR_MIN_SIDE_TARGET = _env_int("DOCUCLAIM_OCR_MIN_SIDE_TARGET", OCR_MAX_SIDE_LEN, 640, OCR_MAX_SIDE_LEN)
OCR_TIMEOUT_SECONDS = _env_int("DOCUCLAIM_OCR_TIMEOUT_SECONDS", 180, 15, 600)
OCR_WORKER_ENABLED = os.getenv("DOCUCLAIM_OCR_WORKER", "false").lower() not in {"0", "false", "no"}
# Reject (for human review) images whose decoded size could OOM a 512 MB box.
OCR_MAX_IMAGE_PIXELS = _env_int("DOCUCLAIM_OCR_MAX_IMAGE_PIXELS", 12_000_000, 1_000_000, 60_000_000)
OCR_MAX_IMAGE_SIDE = _env_int("DOCUCLAIM_OCR_MAX_IMAGE_SIDE", 6000, 2000, 20000)
OCR_DET_LIMIT_SIDE_LEN = _env_int("DOCUCLAIM_OCR_DET_LIMIT_SIDE_LEN", 640, 320, 1280)


class OcrUnavailable(RuntimeError):
    """Raised when no local OCR engine can run; caller flags human review."""


class OcrTooLarge(OcrUnavailable):
    """Image dimensions exceed the safe OCR budget; caller flags human review."""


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
                "image-only PDF pages in-process (a worker subprocess exceeds 512 MB). "
                "No API key or cloud OCR is used.")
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
        "engine_loaded": _worker_alive() or _engine is not None,
        "rapidocr_package": _package_version("rapidocr") if rapid else None,
        "onnxruntime_package": _package_version("onnxruntime") if rapid else None,
        "tesseract_binary": bool(shutil.which("tesseract")),
        "threads": OCR_THREADS,
        "max_side_len": OCR_MAX_SIDE_LEN,
        "timeout_seconds": OCR_TIMEOUT_SECONDS,
        "worker_isolated": bool(OCR_WORKER_ENABLED and rapid),
        "det_limit_side_len": OCR_DET_LIMIT_SIDE_LEN,
        "max_image_pixels": OCR_MAX_IMAGE_PIXELS,
        "note": note,
    }


def _rapidocr_params() -> dict[str, Any]:
    """Memory/CPU-constrained RapidOCR settings for 512 MB / 0.15 CPU hosts."""
    return {
        "Global.log_level": "warning",
        "Global.max_side_len": OCR_MAX_SIDE_LEN,
        # Angle classification loads a third model and rotates every text crop;
        # claim documents are upright scans, so skip it (upside-down pages go
        # to human review via low/empty OCR instead of crashing the box).
        "Global.use_cls": False,
        "Det.limit_side_len": OCR_DET_LIMIT_SIDE_LEN,
        # Default limit_type=min UPSCALES small images to the limit and runs
        # detection at full image size; max caps the det input tensor, the
        # main transient-memory driver on dense documents.
        "Det.limit_type": "max",
        "Rec.rec_batch_num": 1,
        "EngineConfig.onnxruntime.intra_op_num_threads": OCR_THREADS,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
        "EngineConfig.onnxruntime.cpu_ep_cfg.arena_extend_strategy": "kSameAsRequested",
    }


_engine: Any = None
_engine_lock = threading.Lock()
_engine_error: str | None = None


def _get_rapidocr() -> Any:
    """In-process engine (worker process, or fallback when worker disabled)."""
    global _engine, _engine_error
    if _engine is not None:
        return _engine
    with _engine_lock:
        if _engine is None:
            if _engine_error:
                raise OcrUnavailable(_engine_error)
            try:
                try:
                    import cv2

                    cv2.setNumThreads(OCR_THREADS)
                except Exception:
                    pass
                from rapidocr import RapidOCR

                _engine = RapidOCR(params=_rapidocr_params())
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
    "CertificateHolder": "Certificate Holder", "CertificateNumber": "Certificate Number",
    "CertificateNo": "Certificate No", "DateOfIssue": "Date of Issue",
    "IssuingAuthority": "Issuing Authority", "DisabilityPercentage": "Disability Percentage",
    "PercentageOfDisability": "Percentage of Disability",
    "TypeOfDisability": "Type of Disability", "MedicalBoard": "Medical Board",
    "ValidUpto": "Valid Upto", "ValidUpTo": "Valid Upto",
}


def normalize_ocr_line(text: str) -> str:
    line = re.sub(r"\s+", " ", text).strip()
    for merged, repaired in _LABEL_REPAIRS.items():
        line = re.sub(rf"\b{merged}\b", repaired, line)
    # "Label : value" / "Label; value" -> "Label: value" for label lines.
    line = re.sub(r"^([A-Za-z][A-Za-z ]{2,30}?)\s*[;:]\s*", r"\1: ", line)
    return line


def check_image_budget(width: int, height: int) -> None:
    """Raise OcrTooLarge before decoding/OCR if dimensions risk OOM."""
    if width <= 0 or height <= 0:
        raise OcrTooLarge("Image has invalid dimensions; human review required.")
    if max(width, height) > OCR_MAX_IMAGE_SIDE or width * height > OCR_MAX_IMAGE_PIXELS:
        raise OcrTooLarge(
            f"Image is {width}x{height}px, above the safe OCR limit "
            f"({OCR_MAX_IMAGE_SIDE}px side / {OCR_MAX_IMAGE_PIXELS // 1_000_000} megapixels) "
            "for this small instance. Please upload a resized copy; human review required."
        )


def prepare_ocr_image(image: Any) -> Any:
    """Return an RGB PIL image bounded to the OCR side budget.

    Large photos/scans are downscaled (the main OOM driver); small scans are
    upscaled modestly for readability. Never enlarges beyond the cap.
    """
    from PIL import Image

    check_image_budget(image.width, image.height)
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    longest = max(rgb.size)
    if longest > OCR_MAX_SIDE_LEN:
        rgb = rgb.copy()
        rgb.thumbnail((OCR_MAX_SIDE_LEN, OCR_MAX_SIDE_LEN), Image.LANCZOS, reducing_gap=3.0)
    elif longest < OCR_MIN_SIDE_TARGET:
        scale = min(3.0, OCR_MIN_SIDE_TARGET / max(longest, 1))
        if scale > 1.05:
            rgb = rgb.resize(
                (max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))),
                Image.LANCZOS,
            )
    return rgb


def _prepare_image(image: Any) -> Any:
    import numpy as np

    return np.asarray(prepare_ocr_image(image))


def _lines_from_output(output: Any) -> list[OcrLine]:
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
    lines.sort(key=lambda line: (min((p[1] for p in line.box), default=0),
                                 min((p[0] for p in line.box), default=0)))
    return lines


def _run_rapidocr_inprocess(prepared: Any) -> list[OcrLine]:
    import numpy as np

    engine = _get_rapidocr()
    with _engine_lock:  # ONNX sessions are shared; serialise inference
        output = engine(np.asarray(prepared), use_cls=False)
    return _lines_from_output(output)


# --- Isolated OCR worker -------------------------------------------------
# A hung/OOM-killed OCR must not take the web process (and /api/health) down
# with it. The worker is spawned lazily, reused across documents, and
# terminated/restarted on timeout or crash. Requests are serialised.
_worker_proc: Any = None
_worker_conn: Any = None
_worker_lock = threading.Lock()


def _worker_alive() -> bool:
    return _worker_proc is not None and _worker_proc.is_alive()


def _stop_worker() -> None:
    global _worker_proc, _worker_conn
    proc, conn = _worker_proc, _worker_conn
    _worker_proc, _worker_conn = None, None
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    if proc is not None:
        try:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive() and hasattr(proc, "kill"):
                proc.kill()
                proc.join(timeout=5)
        except Exception:
            pass


def _ocr_worker_main(conn: Any) -> None:  # pragma: no cover - runs in child
    try:
        while True:
            try:
                payload = conn.recv()
            except EOFError:
                break
            if payload is None:
                break
            try:
                from PIL import Image

                width, height, raw = payload
                image = Image.frombytes("RGB", (width, height), raw)
                lines = _run_rapidocr_inprocess(image)
                conn.send(("ok", [(l.text, l.confidence, l.box) for l in lines]))
            except OcrUnavailable as exc:
                conn.send(("unavailable", str(exc)))
            except Exception as exc:  # report, stay alive for next document
                conn.send(("error", type(exc).__name__))
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _ensure_worker() -> Any:
    global _worker_proc, _worker_conn
    if _worker_alive() and _worker_conn is not None:
        return _worker_conn
    _stop_worker()
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    proc = ctx.Process(target=_ocr_worker_main, args=(child_conn,),
                       name="docuclaim-ocr-worker", daemon=True)
    proc.start()
    child_conn.close()
    _worker_proc, _worker_conn = proc, parent_conn
    return parent_conn


def _run_rapidocr_worker(prepared: Any) -> list[OcrLine]:
    with _worker_lock:
        try:
            conn = _ensure_worker()
            conn.send((prepared.width, prepared.height, prepared.tobytes()))
        except Exception as exc:
            _stop_worker()
            raise OcrUnavailable(
                f"OCR worker could not start ({type(exc).__name__}); human review required."
            ) from exc
        if not conn.poll(OCR_TIMEOUT_SECONDS):
            _stop_worker()
            raise OcrUnavailable(
                f"OCR timed out after {OCR_TIMEOUT_SECONDS}s on this small instance; "
                "the document was flagged for human review. Try a smaller/clearer copy."
            )
        try:
            status, payload = conn.recv()
        except (EOFError, OSError) as exc:
            _stop_worker()
            raise OcrUnavailable(
                "OCR worker stopped unexpectedly (possible memory limit); "
                "the document was flagged for human review. Try a smaller copy."
            ) from exc
    if status == "ok":
        return [OcrLine(text, float(conf), box) for text, conf, box in payload]
    if status == "unavailable":
        raise OcrUnavailable(str(payload))
    raise OcrUnavailable(f"OCR failed in worker ({payload}); human review required.")


atexit.register(_stop_worker)


_ocr_gate = threading.Lock()


def _release_memory() -> None:
    """Return freed OCR arenas to the OS so repeated uploads don't grow RSS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def run_ocr(image: Any) -> OcrResult:
    """OCR a PIL image locally. Raises OcrUnavailable if no engine can run."""
    if not OCR_ENABLED:
        raise OcrUnavailable("OCR disabled via DOCUCLAIM_OCR_ENABLED.")
    started = time.perf_counter()
    prepared = prepare_ocr_image(image)  # raises OcrTooLarge before heavy work
    if _rapidocr_installed():
        # One OCR at a time: concurrent inference doubles transient tensors.
        # A second upload queues here (health stays responsive via threadpool)
        # instead of OOM-killing the instance.
        if not _ocr_gate.acquire(timeout=OCR_TIMEOUT_SECONDS):
            raise OcrUnavailable(
                "OCR is busy with another document on this small instance; "
                "please retry in a minute. Document flagged for human review.")
        try:
            lines = (_run_rapidocr_worker(prepared) if OCR_WORKER_ENABLED
                     else _run_rapidocr_inprocess(prepared))
        finally:
            _ocr_gate.release()
            del prepared
            _release_memory()
        return OcrResult("\n".join(line.text for line in lines), lines,
                         "rapidocr_onnx", round((time.perf_counter() - started) * 1000, 1))
    if _tesseract_installed():
        import pytesseract

        data = pytesseract.image_to_data(prepared, output_type=pytesseract.Output.DICT)
        lines = []
        for text, conf in zip(data.get("text", []), data.get("conf", [])):
            cleaned = normalize_ocr_line(str(text))
            try:
                confidence = max(0.0, float(conf)) / 100.0
            except (TypeError, ValueError):
                confidence = 0.0
            if cleaned:
                lines.append(OcrLine(cleaned, round(confidence, 4)))
        text = normalize_ocr_line(" ".join(line.text for line in lines))
        return OcrResult(text, lines, "tesseract",
                         round((time.perf_counter() - started) * 1000, 1))
    raise OcrUnavailable("No local OCR engine installed (RapidOCR/Tesseract unavailable).")
