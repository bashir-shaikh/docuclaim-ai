"""Repeated-upload memory benchmark for the 512 MB free tier.

Starts a real Uvicorn server with the current OCR env settings, uploads a
sequence of synthetic documents (image, scanned PDF, large phone-photo-like
JPEG), samples total process-tree RSS throughout, and checks /api/health
during OCR. Usage:

    DOCUCLAIM_OCR_WORKER=false .venv/bin/python scripts/benchmark_memory.py
    DOCUCLAIM_OCR_WORKER=true  .venv/bin/python scripts/benchmark_memory.py

Prints JSON with peak total RSS (MB), per-upload status/latency/doc_type.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PORT = int(os.getenv("BENCH_PORT", "8765"))
BASE = f"http://127.0.0.1:{PORT}"


def tree_rss_mb(root_pid: int) -> float:
    # Scan all processes by PPid: the OCR worker is spawned from a threadpool
    # thread, so /proc/<pid>/task/<pid>/children (main thread only) misses it.
    ppid: dict[int, int] = {}
    rss: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            for line in (entry / "status").read_text().splitlines():
                if line.startswith("PPid:"):
                    ppid[int(entry.name)] = int(line.split()[1])
                elif line.startswith("VmRSS:"):
                    rss[int(entry.name)] = int(line.split()[1])  # kB
        except Exception:
            pass
    total, frontier, seen = 0, [root_pid], set()
    while frontier:
        pid = frontier.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total += rss.get(pid, 0)
        frontier.extend(child for child, parent in ppid.items() if parent == pid)
    return total / 1024.0


def http(method: str, path: str, data: bytes | None = None,
         headers: dict | None = None, timeout: float = 300):
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers=headers or {})
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, round(time.time() - started, 2), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, round(time.time() - started, 2), exc.read()


def upload(name: str, ctype: str, data: bytes):
    boundary = "----bench" + uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; "
            f"filename=\"{name}\"\r\nContent-Type: {ctype}\r\n\r\n").encode() + data + \
           f"\r\n--{boundary}--\r\n".encode()
    return http("POST", "/api/claims/analyze", body,
                {"Content-Type": f"multipart/form-data; boundary={boundary}"})


def large_photo_jpeg() -> bytes:
    """12 MP phone-photo-like document (3000x4000) with readable text."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (3000, 4000), (245, 245, 240))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=110)
    lines = ["Hospital Bill", "Patient Name: Aarav Sharma",
             "Hospital Name: City Care Hospital", "Bill Date: 2026-12-05",
             "Total Amount: 48500.00"]
    y = 300
    for line in lines:
        draw.text((200, y), line, fill=(20, 20, 20), font=font)
        y += 260
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def main() -> int:
    from app.sample_images import SYNTHETIC_IMAGE_DOCS, make_document_image, make_scanned_pdf

    env = dict(os.environ)
    env.setdefault("DOCUCLAIM_DATA_DIR", "/tmp/docuclaim-bench-data")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    peak = [0.0]
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            peak[0] = max(peak[0], tree_rss_mb(proc.pid))
            time.sleep(0.2)

    threading.Thread(target=sampler, daemon=True).start()
    results = []
    try:
        for _ in range(100):
            try:
                status, _, _ = http("GET", "/api/health", timeout=5)
                if status == 200:
                    break
            except Exception:
                time.sleep(0.5)
        idle_rss = round(tree_rss_mb(proc.pid), 1)
        bill = SYNTHETIC_IMAGE_DOCS[2]
        claim = SYNTHETIC_IMAGE_DOCS[0]
        img = make_document_image(bill["title"], bill["lines"])
        pdf = make_scanned_pdf(make_document_image(claim["title"], claim["lines"]))
        photo = large_photo_jpeg()
        sequence = [("hospital-bill.png", "image/png", img),
                    ("claim-scanned.pdf", "application/pdf", pdf),
                    ("hospital-bill.png", "image/png", img),
                    ("photo-bill.jpg", "image/jpeg", photo),
                    ("claim-scanned.pdf", "application/pdf", pdf),
                    ("hospital-bill.png", "image/png", img),
                    ("photo-bill.jpg", "image/jpeg", photo)]
        repeats = int(os.getenv("BENCH_REPEATS", "1"))
        if repeats > 1:
            sequence = sequence * repeats
        dense_path = os.getenv("BENCH_DENSE_FILE")
        if dense_path:
            dense = Path(dense_path).read_bytes()
            ctype = "image/jpeg" if dense_path.endswith((".jpg", ".jpeg")) else "image/png"
            sequence = [(Path(dense_path).name, ctype, dense)] * max(1, repeats)
        health_during = None
        for index, (name, ctype, data) in enumerate(sequence):
            if index == 3:  # health check while the large photo OCRs
                holder: dict = {}
                thread = threading.Thread(
                    target=lambda: holder.__setitem__("r", upload(name, ctype, data)))
                thread.start()
                time.sleep(1.0)
                health_during = http("GET", "/api/health", timeout=10)[:2]
                thread.join()
                status, latency, body = holder["r"]
            else:
                status, latency, body = upload(name, ctype, data)
            doc_type = None
            try:
                doc_type = json.loads(body)["documents"][0]["doc_type"]
            except Exception:
                pass
            results.append({"file": name, "status": status, "seconds": latency,
                            "doc_type": doc_type,
                            "rss_after_mb": round(tree_rss_mb(proc.pid), 1)})
        status, _, body = http("GET", "/api/health", timeout=10)
        health = json.loads(body) if status == 200 else {}
        print(json.dumps({
            "worker": env.get("DOCUCLAIM_OCR_WORKER", "(default)"),
            "max_side": env.get("DOCUCLAIM_OCR_MAX_SIDE_LEN", "(default)"),
            "idle_rss_mb": idle_rss,
            "peak_tree_rss_mb": round(peak[0], 1),
            "health_during_ocr": health_during,
            "ocr_status": health.get("ocr"),
            "uploads": results,
        }, indent=2))
        ok = all(r["status"] == 201 for r in results)
        return 0 if ok else 1
    finally:
        stop.set()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
