from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ALLOWED_EXTENSIONS, BASE_DIR, MAX_FILE_BYTES, MAX_FILES
from .extraction import extract_document, ocr_status
from .reports import report_html, report_pdf
from .samples import SAMPLES, build_sample
from .security import mask_value, safe_filename, validate_magic
from .store import ClaimStore
from .verification import analyze_documents

app = FastAPI(title="DocuClaim AI", version="1.0.0",
              description="Insurance claim document verification with evidence, confidence scores and human review.")
store = ClaimStore()
STATIC_DIR = BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Always return a readable JSON detail (never a blank frontend error)."""
    return JSONResponse(
        status_code=500,
        content={"detail": "Server error while processing this request. "
                           "Please wait a few seconds and retry; if it repeats, "
                           "try fewer or smaller documents."},
    )


class FieldReview(BaseModel):
    action: str = Field(pattern="^(approve|correct)$")
    corrected_value: str | None = None
    note: str = ""


class CheckResolve(BaseModel):
    note: str = ""


class NoteCreate(BaseModel):
    note: str = Field(min_length=1, max_length=1000)
    reviewer: str = "reviewer"


def _claim_or_404(claim_id: str) -> dict[str, Any]:
    claim = store.get(claim_id)
    if not claim:
        raise HTTPException(404, "Claim folder not found")
    return claim


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok", "service": "DocuClaim AI", "version": app.version,
        "ocr": ocr_status(), "storage": "sqlite", "synthetic_demo_data": True,
        "ai_final_decision": False,
        "limits": {"max_files": MAX_FILES, "max_file_bytes": MAX_FILE_BYTES,
                   "allowed_extensions": sorted(ALLOWED_EXTENSIONS)},
    }


@app.get("/api/samples")
def samples() -> list[dict[str, str]]:
    return [{"id": key, "title": title, "description": description}
            for key, (title, description) in SAMPLES.items()]


@app.post("/api/samples/{sample_id}/analyze", status_code=201)
def analyze_sample(sample_id: str) -> dict[str, Any]:
    if sample_id not in SAMPLES:
        raise HTTPException(404, "Sample folder not found")
    raw = [extract_document(filename, data) for filename, data in build_sample(sample_id)]
    payload = analyze_documents(raw, SAMPLES[sample_id][0], f"sample:{sample_id}")
    return store.create(payload)


@app.post("/api/claims/analyze", status_code=201)
async def analyze_upload(files: list[UploadFile] = File(...), title: str = "Uploaded claim folder") -> dict[str, Any]:
    if not files:
        raise HTTPException(400, "Upload at least one document")
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"Maximum {MAX_FILES} files per claim folder")
    raw_documents = []
    for upload in files:
        filename = safe_filename(upload.filename or "document")
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(415, f"Unsupported file type: {filename}")
        data = await upload.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, f"File too large: {filename} (maximum {MAX_FILE_BYTES // (1024 * 1024)} MB per file)")
        if not validate_magic(filename, data):
            raise HTTPException(415, f"File content does not match extension: {filename}")
        # OCR/extraction is CPU-heavy sync work. Running it inline in this
        # async endpoint blocked the event loop, starved /api/health during
        # OCR and contributed to Render health-check timeouts/restarts.
        raw_documents.append(await asyncio.to_thread(extract_document, filename, data))
        del data
    payload = await asyncio.to_thread(analyze_documents, raw_documents, title[:120], "upload")
    return await asyncio.to_thread(store.create, payload)


@app.get("/api/claims")
def list_claims() -> list[dict[str, Any]]:
    return [{
        "id": c["id"], "title": c["title"], "source": c["source"], "status": c["status"],
        "readiness_score": c["readiness_score"], "risk_level": c["risk_level"],
        "created_at": c.get("created_at"), "summary": c["summary"],
    } for c in store.list()]


@app.get("/api/dashboard")
def dashboard() -> dict[str, Any]:
    claims = store.list()
    evaluation_path = BASE_DIR / "docs" / "evaluation-results.json"
    evaluation = json.loads(evaluation_path.read_text()) if evaluation_path.exists() else None
    return {
        "total_claims": len(claims),
        "ready_for_human_decision": sum(c["status"] == "ready_for_human_decision" for c in claims),
        "needs_human_review": sum(c["status"] == "needs_human_review" for c in claims),
        "incomplete": sum(c["status"] == "incomplete" for c in claims),
        "high_risk": sum(c["risk_level"] == "high" for c in claims),
        "average_readiness": round(sum(c["readiness_score"] for c in claims) / len(claims), 1) if claims else 0,
        "review_queue": [c["id"] for c in claims if c["status"] != "ready_for_human_decision"],
        "evaluation": evaluation,
    }


@app.get("/api/claims/{claim_id}")
def get_claim(claim_id: str) -> dict[str, Any]:
    claim = _claim_or_404(claim_id)
    claim["audit_log"] = store.audit_log(claim_id)
    return claim


@app.patch("/api/claims/{claim_id}/fields/{field_id}")
def review_field(claim_id: str, field_id: str, review: FieldReview) -> dict[str, Any]:
    claim = _claim_or_404(claim_id)
    for field in claim["fields"]:
        if field["id"] == field_id:
            if review.action == "correct":
                if not review.corrected_value:
                    raise HTTPException(400, "corrected_value is required for correction")
                corrected = review.corrected_value.strip()[:200]
                field["corrected_value"] = mask_value(field["name"], corrected)
                field["status"] = "corrected"
            else:
                field["status"] = "approved"
            field["reviewer_note"] = review.note[:500]
            store.audit(claim_id, f"field_{field['status']}",
                        f"{field['label']} reviewed. Note: {review.note[:200]}")
            return store.save(claim)
    raise HTTPException(404, "Field not found")


@app.post("/api/claims/{claim_id}/checks/{check_id}/resolve")
def resolve_check(claim_id: str, check_id: str, body: CheckResolve) -> dict[str, Any]:
    claim = _claim_or_404(claim_id)
    for check in claim["checks"]:
        if check["id"] == check_id:
            check["resolved"] = True
            check["resolution_note"] = body.note[:500]
            store.audit(claim_id, "check_resolved", f"{check['title']}. Note: {body.note[:200]}")
            return store.save(claim)
    raise HTTPException(404, "Check not found")


@app.post("/api/claims/{claim_id}/notes", status_code=201)
def add_note(claim_id: str, body: NoteCreate) -> dict[str, Any]:
    claim = _claim_or_404(claim_id)
    claim["reviewer_notes"].append({"reviewer": body.reviewer[:80], "note": body.note})
    store.audit(claim_id, "reviewer_note", body.note[:500])
    return store.save(claim)


@app.delete("/api/claims/{claim_id}", status_code=204)
def delete_claim(claim_id: str) -> Response:
    if not store.delete(claim_id):
        raise HTTPException(404, "Claim folder not found")
    return Response(status_code=204)


@app.get("/api/claims/{claim_id}/report.html", response_class=HTMLResponse)
def html_report(claim_id: str) -> HTMLResponse:
    claim = _claim_or_404(claim_id)
    return HTMLResponse(report_html(claim, store.audit_log(claim_id)))


@app.get("/api/claims/{claim_id}/report.pdf")
def pdf_report(claim_id: str) -> Response:
    claim = _claim_or_404(claim_id)
    return Response(report_pdf(claim, store.audit_log(claim_id)), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="docuclaim-{claim_id}.pdf"'})


@app.get("/api/claims/{claim_id}/report.json")
def json_report(claim_id: str) -> JSONResponse:
    claim = _claim_or_404(claim_id)
    claim["audit_log"] = store.audit_log(claim_id)
    return JSONResponse(claim, headers={
        "Content-Disposition": f'attachment; filename="docuclaim-{claim_id}.json"'})
