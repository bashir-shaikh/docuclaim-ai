from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ocr import (OCR_MAX_SIDE_LEN, OcrResult, OcrTooLarge, OcrUnavailable,
                  check_image_budget, ocr_status, run_ocr)
from .security import mask_text, safe_filename

__all__ = ["RawDocument", "extract_document", "ocr_status"]

# Cap OCR work per PDF so one upload cannot monopolise a 0.15-CPU free
# instance (512 MB RAM). Remaining scanned pages are flagged for review.
MAX_OCR_PDF_PAGES = max(1, min(10, int(os.getenv("DOCUCLAIM_OCR_MAX_PDF_PAGES", "2"))))
LOW_OCR_CONFIDENCE = 0.75


@dataclass
class RawDocument:
    filename: str
    pages: list[str]
    extraction_method: str
    sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.pages)


def extract_document(filename: str, data: bytes) -> RawDocument:
    filename = safe_filename(filename)
    digest = hashlib.sha256(data).hexdigest()
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(filename, data, digest)
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        return _extract_image(filename, data, digest)
    return RawDocument(filename, [""], "unsupported", digest, warnings=["Unsupported file type."])


def _ocr_metadata(results: list[OcrResult]) -> dict[str, Any]:
    lines = [line for result in results for line in result.lines]
    return {
        "ocr_engine": results[0].engine if results else None,
        "ocr_line_count": len(lines),
        "ocr_mean_confidence": round(sum(l.confidence for l in lines) / len(lines), 4) if lines else 0.0,
        "ocr_min_confidence": round(min((l.confidence for l in lines), default=0.0), 4),
        "ocr_elapsed_ms": round(sum(r.elapsed_ms for r in results), 1),
        # Evidence lines are masked before storage: ID/account numbers must
        # not leak into the claim JSON or reports.
        "ocr_lines": [{"text": mask_text(line.text)[:240], "confidence": line.confidence,
                       "box": line.box} for line in lines[:80]],
    }


def _ocr_warnings(results: list[OcrResult]) -> list[str]:
    warnings: list[str] = []
    lines = [line for result in results for line in result.lines]
    if results and not lines:
        warnings.append("OCR found no readable text in this document. Human review required; no text was invented.")
    elif lines:
        mean = sum(l.confidence for l in lines) / len(lines)
        low = sum(1 for l in lines if l.confidence < 0.6)
        if mean < LOW_OCR_CONFIDENCE:
            warnings.append(
                f"OCR mean confidence is low ({mean:.0%}); extracted fields need human confirmation.")
        elif low:
            warnings.append(f"{low} OCR line(s) have low confidence (<60%); reviewer should check the original.")
    return warnings


def _extract_image(filename: str, data: bytes, digest: str) -> RawDocument:
    metadata: dict[str, Any] = {}
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            metadata = {"image_format": image.format, "width": image.width, "height": image.height}
            # Guard on header dimensions before decoding pixels into memory.
            # JPEGs can be draft-decoded small; other huge images are flagged
            # for human review instead of risking an OOM kill of the service.
            try:
                check_image_budget(image.width, image.height)
            except OcrTooLarge as exc:
                if image.format == "JPEG":
                    image.draft("RGB", (OCR_MAX_SIDE_LEN, OCR_MAX_SIDE_LEN))
                else:
                    return RawDocument(filename, [""], "ocr_too_large", digest, metadata,
                                       [f"{exc} Image text was not extracted or invented."])
            image.load()
            metadata["decoded_width"] = image.width
            metadata["decoded_height"] = image.height
            try:
                result = run_ocr(image)
            except OcrUnavailable as exc:
                return RawDocument(
                    filename, [""], "ocr_too_large" if isinstance(exc, OcrTooLarge) else "ocr_unavailable",
                    digest, metadata,
                    [f"{exc} Image text was not extracted or invented. Human review required."],
                )
            except Exception as exc:  # OCR crash must become a review flag
                return RawDocument(
                    filename, [""], "ocr_failed", digest, metadata,
                    [f"OCR failed ({type(exc).__name__}); image text was not invented. Human review required."],
                )
    except Exception as exc:
        return RawDocument(filename, [""], "image_unreadable", digest, metadata,
                           [f"Image could not be read: {type(exc).__name__}."])
    metadata.update(_ocr_metadata([result]))
    method = f"{result.engine}_ocr" if result.lines else "ocr_no_text"
    return RawDocument(filename, [result.text], method, digest, metadata, _ocr_warnings([result]))


def _page_images(page: Any) -> list[Any]:
    """Embedded images of a PDF page (how scanned pages are stored)."""
    images = []
    try:
        for embedded in page.images:
            try:
                pil_image = embedded.image
                if pil_image is not None and pil_image.width >= 200 and pil_image.height >= 200:
                    images.append(pil_image)
            except Exception:
                continue  # e.g. JBIG2/JPEG2000 variants Pillow cannot decode
    except Exception:
        return []
    # Largest first: the page scan, not logos/stamps.
    # One page scan per page only: extra embedded images multiply OCR
    # memory/time on a free instance and are usually logos/stamps.
    return sorted(images, key=lambda im: im.width * im.height, reverse=True)[:1]


def _extract_pdf(filename: str, data: bytes, digest: str) -> RawDocument:
    warnings: list[str] = []
    pages: list[str] = []
    metadata: dict[str, Any] = {}
    ocr_results: list[OcrResult] = []
    ocr_pages = 0
    embedded_text_pages = 0
    scanned_without_image = 0
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            warnings.append("PDF is encrypted; text could not be extracted.")
        if reader.metadata:
            metadata = {str(k).lstrip("/"): str(v) for k, v in reader.metadata.items() if v}
        for page in reader.pages[:30]:
            text = page.extract_text() or ""
            if len(text.strip()) >= 20:
                embedded_text_pages += 1
                pages.append(text)
                continue
            # Image-only (scanned) page: OCR its embedded page image locally.
            if ocr_pages >= MAX_OCR_PDF_PAGES:
                pages.append(text)
                warnings.append(
                    f"Scanned PDF page skipped: OCR page limit ({MAX_OCR_PDF_PAGES}) reached. Human review required.")
                continue
            images = _page_images(page)
            if not images:
                scanned_without_image += 1
                pages.append(text)
                continue
            page_texts: list[str] = []
            for image in images:
                try:
                    result = run_ocr(image)
                except OcrUnavailable as exc:
                    warnings.append(f"{exc} Scanned PDF text was not invented. Human review required.")
                    result = None
                except Exception as exc:
                    warnings.append(f"OCR failed on a scanned PDF page ({type(exc).__name__}). Human review required.")
                    result = None
                if result is not None:
                    ocr_results.append(result)
                    if result.text.strip():
                        page_texts.append(result.text)
            ocr_pages += 1
            pages.append("\n".join(page_texts) if page_texts else text)
    except Exception as exc:  # corrupt PDF should become a review flag, not a crash
        warnings.append(f"PDF text extraction failed: {type(exc).__name__}.")
        pages = [""]

    if ocr_results:
        metadata.update(_ocr_metadata(ocr_results))
        metadata["ocr_pages"] = ocr_pages
        warnings.extend(_ocr_warnings(ocr_results))
    if scanned_without_image:
        warnings.append(
            "Some PDF page(s) have no embedded text and no extractable page image, so they could not be OCR'd "
            "locally (vector-drawn pages need a PDF renderer). Human review required.")
    if not any(p.strip() for p in pages) and not warnings:
        warnings.append("No embedded PDF text found and OCR extracted nothing. This document needs human review.")
    if ocr_results and embedded_text_pages:
        method = "pdf_embedded_text+ocr"
    elif ocr_results:
        method = "pdf_scanned_ocr"
    else:
        method = "pdf_embedded_text"
    return RawDocument(filename, pages or [""], method, digest, metadata, warnings)
