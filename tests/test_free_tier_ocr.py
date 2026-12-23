"""Regression tests for the Render free-tier OCR OOM/health-check failure.

Live evidence: instance exceeded 512 MB during OCR upload, then health
checks timed out and the service restarted; the UI showed a blank "Error:".
"""
import asyncio
import io
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.extraction as extraction
import app.main as main
import app.ocr as ocr
from app.extraction import RawDocument, extract_document
from app.main import app
from app.ocr import OcrUnavailable, prepare_ocr_image
from app.sample_images import SYNTHETIC_IMAGE_DOCS, make_document_image

ROOT = Path(__file__).resolve().parent.parent
client = TestClient(app)


def test_prepare_ocr_image_downscales_large_and_upscales_small():
    large = prepare_ocr_image(Image.new("RGB", (4000, 3000), "white"))
    assert max(large.size) == ocr.OCR_MAX_SIDE_LEN == 1280
    small = prepare_ocr_image(Image.new("RGB", (400, 300), "white"))
    assert max(small.size) == 1200  # 3x upscale cap, within 1280px budget


def test_huge_image_is_flagged_without_ocr(monkeypatch):
    def must_not_run(image):  # pragma: no cover - failure path
        raise AssertionError("OCR must not run on over-budget images")

    monkeypatch.setattr(extraction, "run_ocr", must_not_run)
    buffer = io.BytesIO()
    Image.new("RGB", (6001, 20), "white").save(buffer, format="PNG")
    raw = extract_document("huge.png", buffer.getvalue())
    assert raw.extraction_method == "ocr_too_large"
    assert raw.text == ""
    assert any("human review" in w.lower() for w in raw.warnings)


def test_ocr_crash_becomes_human_review_not_http_500(monkeypatch):
    def crash(image):
        raise RuntimeError("simulated OCR crash")

    monkeypatch.setattr(extraction, "run_ocr", crash)
    spec = SYNTHETIC_IMAGE_DOCS[2]
    response = client.post(
        "/api/claims/analyze?title=OCR%20crash%20test",
        files=[("files", (spec["filename"],
                           make_document_image(spec["title"], spec["lines"]),
                           "image/png"))],
    )
    assert response.status_code == 201
    claim = response.json()
    assert claim["documents"][0]["extraction_method"] == "ocr_failed"
    assert claim["status"] != "ready_for_human_decision"
    assert client.delete(f"/api/claims/{claim['id']}").status_code == 204


def test_ocr_worker_timeout_stops_worker(monkeypatch):
    class FakeConn:
        def send(self, payload):
            self.payload = payload

        def poll(self, timeout):
            return False

    stopped = []
    monkeypatch.setattr(ocr, "_ensure_worker", lambda: FakeConn())
    monkeypatch.setattr(ocr, "_stop_worker", lambda: stopped.append(True))
    with pytest.raises(OcrUnavailable, match="timed out"):
        ocr._run_rapidocr_worker(Image.new("RGB", (100, 50), "white"))
    assert stopped == [True]


def test_frontend_never_shows_blank_error():
    js = (ROOT / "static" / "app.js").read_text()
    assert "temporarily unavailable" in js
    assert "Request timed out" in js
    assert 'message || "Something went wrong' in js
    assert "timeoutMs: 300000" in js


def test_render_free_tier_ocr_limits():
    render = (ROOT / "render.yaml").read_text()
    assert 'DOCUCLAIM_OCR_THREADS\n        value: "1"' in render
    assert 'DOCUCLAIM_OCR_MAX_SIDE_LEN\n        value: "1280"' in render
    assert 'DOCUCLAIM_OCR_MAX_PDF_PAGES\n        value: "2"' in render
    # Worker subprocess duplicated memory and OOM-killed a second time.
    assert 'DOCUCLAIM_OCR_WORKER\n        value: "false"' in render
    assert 'DOCUCLAIM_OCR_DET_LIMIT_SIDE_LEN\n        value: "640"' in render
    assert ocr.OCR_THREADS == 1
    assert ocr.OCR_WORKER_ENABLED is False
    params = ocr._rapidocr_params()
    assert params["Det.limit_type"] == "max"  # default "min" = full-size det
    assert params["Det.limit_side_len"] == 640
    assert ocr.OCR_MAX_IMAGE_PIXELS == 12_000_000


def test_health_responsive_during_slow_extraction(monkeypatch):
    """Upload extraction must not block the event loop / health checks."""

    def slow_extract(filename, data):
        time.sleep(1.5)
        return RawDocument(filename, ["Hospital Bill\nTotal Amount: 1.00"],
                           "pdf_embedded_text", "0" * 64)

    monkeypatch.setattr(main, "extract_document", slow_extract)

    async def scenario():
        import httpx

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport,
                                     base_url="http://test") as http:
            upload = asyncio.create_task(http.post(
                "/api/claims/analyze",
                files=[("files", ("bill.pdf", b"%PDF-1.4 fake", "application/pdf"))],
            ))
            await asyncio.sleep(0.2)
            started = time.perf_counter()
            health = await http.get("/api/health")
            health_seconds = time.perf_counter() - started
            assert health.status_code == 200
            assert health_seconds < 1.0
            assert not upload.done()
            response = await upload
            assert response.status_code == 201
            await http.delete(f"/api/claims/{response.json()['id']}")

    asyncio.run(scenario())


def test_ocr_gate_serialises_and_releases(monkeypatch):
    """Concurrent OCR must queue on the gate, not run inference in parallel."""
    import threading

    monkeypatch.setattr(ocr, "_rapidocr_installed", lambda: True)
    active = []
    peak = [0]

    def fake_inprocess(prepared):
        active.append(1)
        peak[0] = max(peak[0], len(active))
        time.sleep(0.3)
        active.pop()
        return [ocr.OcrLine("Hospital Bill", 0.99, [])]

    monkeypatch.setattr(ocr, "_run_rapidocr_inprocess", fake_inprocess)
    image = Image.new("RGB", (800, 600), "white")
    threads = [threading.Thread(target=ocr.run_ocr, args=(image,))
               for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert peak[0] == 1
    assert not ocr._ocr_gate.locked()
