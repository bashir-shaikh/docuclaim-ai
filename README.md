# DocuClaim AI — Smart Document Verification & Claim Automation

DocuClaim AI turns a folder of insurance claim documents into a structured verification report in minutes. It classifies documents, extracts fields with confidence scores and evidence, detects missing/expired/inconsistent information, and sends uncertain items to a human reviewer.

> **Guardrail:** DocuClaim AI does **not** approve or reject a claim. It prepares evidence; a human reviewer makes the final decision.

**Live demo:** https://docuclaim-ai.onrender.com/  
**GitHub:** https://github.com/bashir-shaikh/docuclaim-ai

> Free-tier note: the Render free instance (512 MB RAM, 0.15 CPU) can take a minute or more to wake from cold start, and the first OCR document also loads the OCR models. Claim data on the public demo is stored in ephemeral SQLite under `/tmp` and can reset on restart/redeploy — do not upload real personal documents to the public demo.

![Dashboard preview](docs/dashboard-preview.svg)

## Why this project matters

Insurance, banking and business operations teams manually check document folders for claims, KYC and onboarding. That work is slow and inconsistent: documents are missing, names or policy numbers differ, bills do not match claim amounts, IDs expire, and low-quality scans hide important fields.

DocuClaim AI automates the first verification pass while keeping every flag explainable.

## Demo flow

1. Open the dashboard.
2. Choose a one-click synthetic claim folder:
   - Clean health claim
   - Missing documents claim
   - Mismatched documents claim
   - Expired / tamper-risk claim
3. Or upload your own PDF/image claim documents.
4. Review document classification, extracted fields, confidence, evidence and checklist.
5. Approve/correct fields, resolve flags and add reviewer notes.
6. Export the verification report as HTML, PDF or JSON.

All sample people and numbers are fictional.

## Features

- Multi-file PDF/image upload with type, size and magic-byte validation
- One-click synthetic sample folders: clean, missing, mismatched, expired/tamper-risk
- Document classification:
  - Claim form
  - ID proof
  - Policy copy
  - Hospital bill
  - Garage bill
  - Discharge summary
  - Repair estimate
  - Medical / disability certificate (supporting medical document)
  - Bank details
  - Unknown
- Embedded-PDF text extraction with `pypdf`
- **Real local OCR** for uploaded images and image-only (scanned) PDF pages: RapidOCR PP-OCR models on ONNX Runtime (CPU, models bundled in the wheel — no API key, no cloud OCR, no model download)
- Per-line OCR confidence and bounding-box evidence (masked before storage); field confidence tracks measured OCR confidence
- OCR label repair (e.g. `AdmissionDate:` → `Admission Date:`), large-image downscaling and small-scan upscaling
- Honest OCR fallback: if OCR is unavailable/fails or finds no text, nothing is invented; the document is flagged for human review
- Structured field extraction with confidence scores and evidence:
  - Claimant name, date of birth, policy number, claim number
  - Incident/admission/discharge/bill/policy/expiry dates
  - Claim, bill and estimated amounts
  - Hospital/garage, bank account last 4, ID last 4, vehicle number
  - Certificate holder/patient, masked certificate number, issue date,
    issuing authority/hospital/doctor, disability type and percentage when present
- Explainable classification signals; a filename is only a weak hint and cannot
  classify a document by itself without supporting document text
- Sensible automatic titles for single-document uploads (for example,
  "Disability certificate verification" or "Unknown document verification")
- Missing document and missing field detection
- Expired ID/policy checks
- Duplicate file detection by SHA-256 hash
- Cross-document consistency checks:
  - Name, DOB, policy number, claim number, bank account
  - Claim amount vs bill amount
  - Incident date inside policy period
  - Admission/discharge date order
  - Bill arithmetic: subtotal + tax vs total
- Tamper-risk signals, clearly labelled as **risk signals, not proof**:
  - Edited-copy / font-mismatch text signals
  - PDF producer metadata signals
  - Duplicate documents
  - Arithmetic inconsistencies
- Verification checklist with `pass`, `fail` and `needs_review`
- Readiness score and risk level with reasons
- Human review workflow:
  - Approve fields
  - Correct fields
  - Resolve flags
  - Add reviewer notes
  - Persisted audit log
- Dashboard with claim list, review queue, stats and evaluation metrics
- Printable HTML report, downloadable PDF report and JSON export
- Delete-claim retention control
- Sensitive account/ID/certificate-number masking in UI, reports and stored field values

## Architecture

![Architecture](docs/architecture.svg)

```text
Claim folder upload / synthetic sample
        ↓
Extraction layer
  PDF embedded text · RapidOCR ONNX OCR for images/scanned pages · warnings
        ↓
Document AI layer
  Keyword-signal classification · regex field extraction
  Confidence scoring · evidence snippets
        ↓
Verification engine
  Required documents · missing fields · expiry · duplicates
  Cross-document consistency · tamper-risk signals
        ↓
Human review dashboard
  Approve/correct · resolve · notes · audit log
        ↓
HTML / PDF / JSON verification report
```

### Tech stack

- **Backend:** Python, FastAPI, Pydantic
- **Frontend:** HTML, CSS, vanilla JavaScript served by FastAPI
- **Storage:** SQLite
- **Document processing:** pypdf, Pillow, RapidOCR + ONNX Runtime (local OCR), ReportLab
- **Reports:** ReportLab PDF + printable HTML + JSON
- **Tests:** pytest + FastAPI TestClient
- **Deployment:** Render free web service from `render.yaml` (Dockerfile also included)

## Run locally

```bash
cd docuclaim-ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/evaluate.py
uvicorn app.main:app --reload --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

Health check:

```bash
curl http://127.0.0.1:8000/api/health
```

Run tests:

```bash
python -m pytest -q
```

## Local OCR (images and scanned PDFs)

OCR is included in `requirements.txt` and runs fully locally:

- **Engine:** RapidOCR (PP-OCR detection/recognition models) on ONNX Runtime, CPU only. Models ship inside the wheel, so there is no API key, cloud call or runtime model download. Tesseract + `pytesseract` is still honoured as a fallback if already installed on the host.
- **Images:** PNG/JPG/WebP uploads are OCR'd with per-line confidence and bounding boxes.
- **Scanned PDFs:** pages without embedded text have their largest embedded page image extracted with `pypdf` and OCR'd (up to `DOCUCLAIM_OCR_MAX_PDF_PAGES`, default 2 on the free tier). Mixed PDFs use embedded text where present and OCR only on scanned pages.
- **Fallback:** if OCR is disabled (`DOCUCLAIM_OCR_ENABLED=false`), unavailable, fails, or finds no readable text, the document is flagged for human review and no text is invented. Low mean OCR confidence also raises a review warning.
- **Free-tier limits (important):** Render free provides only 512 MB RAM and 0.15 CPU. Two live OOMs shaped the current settings: (1) original OCR (2 threads, 2000 px, angle classifier) exceeded 512 MB; (2) an isolated OCR worker subprocess also exceeded 512 MB on a real upload, because web + worker duplicate Python/NumPy/OpenCV/model memory (measured repeated-upload process-tree peak ~562-577 MB with worker vs ~455-467 MB in-process before detection capping). OCR therefore runs **in-process** by default (`DOCUCLAIM_OCR_WORKER=false`), 1 thread, `DOCUCLAIM_OCR_MAX_SIDE_LEN=1280`, angle classification off, recognition batch 1, and detection input capped via `Det.limit_type=max` + `DOCUCLAIM_OCR_DET_LIMIT_SIDE_LEN=640` (RapidOCR default `limit_type=min` runs detection at full image size — the main transient-memory driver). Large images are downscaled before OCR; images above 6000 px side / 12 megapixels are flagged for human review instead of decoded; at most 2 scanned PDF pages are OCR'd per document; one OCR runs at a time (others queue); memory is returned to the OS after each document. Upload extraction runs in a threadpool so `/api/health` stays responsive during OCR. Reproduce with `scripts/benchmark_memory.py` (repeated synthetic + dense-photo uploads, process-tree RSS).
- **Cost/latency:** the OCR stack adds roughly 250 MB of installed wheels (OpenCV headless, ONNX Runtime, NumPy, RapidOCR models). Locally (1 thread, in-process, det capped at 640) repeated uploads peaked at ~309 MB total RSS for a dense 3000x4000 photo document (~6.6 s warm locally) and settled ~222 MB between uploads, versus ~577 MB peak with the worker subprocess. On Render free (0.15 CPU) expect much slower OCR (tens of seconds) and cold starts; upload one document first to wake the service.
- `/api/health` reports the active OCR engine and package versions honestly.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service, OCR, storage and upload-limit status |
| GET | `/api/samples` | List synthetic sample folders |
| POST | `/api/samples/{sample_id}/analyze` | Analyze a sample folder |
| POST | `/api/claims/analyze` | Upload and analyze claim documents |
| GET | `/api/claims` | List claim folders |
| GET | `/api/dashboard` | Dashboard stats and evaluation metrics |
| GET | `/api/claims/{claim_id}` | Claim detail with audit log |
| PATCH | `/api/claims/{claim_id}/fields/{field_id}` | Approve or correct a field |
| POST | `/api/claims/{claim_id}/checks/{check_id}/resolve` | Resolve a checklist flag |
| POST | `/api/claims/{claim_id}/notes` | Add reviewer note |
| DELETE | `/api/claims/{claim_id}` | Delete claim and audit log |
| GET | `/api/claims/{claim_id}/report.html` | Printable HTML report |
| GET | `/api/claims/{claim_id}/report.pdf` | PDF report |
| GET | `/api/claims/{claim_id}/report.json` | JSON report |

Interactive API docs are available at `/docs` when the server is running.

## Evaluation

Evaluation script:

```bash
python scripts/evaluate.py
```

Dataset: **20 labelled synthetic claim folders** — clean, missing, mismatch, expired and arithmetic cases, four each. Format variations include alternate field labels, `dd/mm/yyyy` dates, comma-formatted amounts and one unknown document.

Latest saved results are in [`docs/evaluation-results.json`](docs/evaluation-results.json).

| Metric | Result |
|---|---:|
| Documents evaluated | 113 |
| Document classification accuracy | 100% |
| Field extraction accuracy | 100% |
| Missing-document precision / recall | 100% / 100% |
| Inconsistency precision / recall | 100% / 100% |
| Human-review rate | 85% |
| Average analysis latency | ~8 ms per folder |

### OCR evaluation

Dataset: **9 synthetic image documents** — 4 clean renders, 4 degraded scans (rotated 1.5°, blurred, low-contrast, JPEG) and 1 image-only scanned PDF, generated locally by `app/sample_images.py` with fictional data. The clean/degraded set includes a synthetic disability certificate.

| OCR metric | Result |
|---|---:|
| Engine | RapidOCR PP-OCR on ONNX Runtime (local CPU) |
| Document classification accuracy | 100% (9/9) |
| Field extraction accuracy | 100% (40/40 field checks) |
| Mean OCR line confidence | 99.3% |
| Average latency | ~582 ms per document (1-thread constrained settings) |

**Honest limitation:** all evaluation documents are synthetic and generated for this project (one font/layout family). The metrics prove the pipeline and regression behaviour; they do **not** prove real-world insurer accuracy, real scan/photo OCR quality, handwriting recognition or fraud-detection performance. Real deployment would need labelled documents from actual layouts, privacy review and human-labelled validation.

## Security and privacy

- Synthetic demo data only
- No API keys or secrets required; OCR runs locally, documents are not sent to any cloud OCR service
- Maximum 10 files and 5 MB per file by default
- Extension and magic-byte validation
- Safe display filenames; uploads are processed in memory and not written by user-supplied path
- Account and ID numbers are masked to last 4 digits; certificate numbers show only first/last 3 characters
- Long digit sequences are masked in evidence snippets and text previews
- Claim folders can be deleted with their audit log
- Low-confidence and risky items go to human review
- Tamper outputs are risk signals, not fraud proof
- AI never makes the final claim decision

## Limitations

- Classification is transparent keyword-signal scoring, not yet a trained ML classifier.
- Field extraction is label/regex based; unusual layouts may need new patterns or a layout-aware Document AI model.
- Scanned-PDF OCR reads the embedded page image; vector-drawn PDF pages with neither embedded text nor a page image cannot be rendered locally yet and are flagged for human review.
- OCR is tuned for printed English documents; handwriting, stamps, heavy skew and low-resolution phone photos will degrade accuracy and should be caught by confidence/review flags.
- SQLite is suitable for local/demo use; production should use managed Postgres, object storage, authentication, role-based access and encryption.
- No real insurer policy rules are encoded; required-document rules are a demo template.
- Public demo storage is ephemeral SQLite under `/tmp` on Render free and can reset on restart/redeploy; do not upload real personal documents to the public demo.

## Future improvements

- Train document classifier on labelled layouts
- Add layout-aware extraction using OCR bounding boxes for field regions
- Render vector-drawn PDF pages (e.g. PyMuPDF/poppler) for OCR
- Add banking KYC and motor-claim templates
- Add reviewer roles, authentication and assignment queues
- Add duplicate-claim search across folders
- Add policy-rule configuration per insurer
- Benchmark OCR on real-world-style scans and phone photos

## Resume bullets

> Use only after Bashir has tested the project himself and approved GitHub/deployment wording.

- Built DocuClaim AI, a full-stack insurance document verification system that classifies claim documents, extracts structured fields with confidence scores and evidence, and detects missing, expired and cross-document inconsistent information.
- Implemented human-in-the-loop review with field correction, flag resolution, reviewer notes, audit logging and HTML/PDF/JSON verification reports.
- Created a labelled synthetic evaluation harness covering clean, missing, mismatched, expired and arithmetic-error claim folders plus clean/degraded/scanned-PDF OCR documents, with classification, extraction, missing-detection, inconsistency and OCR confidence metrics.
- Integrated local RapidOCR/ONNX OCR for images and scanned PDF pages with per-line confidence, bounding-box evidence, masked evidence storage and an honest human-review fallback when OCR is unavailable.
- Added privacy and security controls including upload validation, sensitive-field masking, duplicate hashing, retention deletion and no AI final claim decision.

## 30-second interview pitch

“DocuClaim AI solves a real insurance operations problem. Teams manually check claim folders for missing documents, mismatched names or policy numbers, expired IDs and bill amount errors. My system accepts a document folder, classifies each document, extracts fields with confidence and evidence, runs cross-document consistency checks, and generates a verification report. Uncertain or risky items go to a human reviewer with an audit trail. The AI does not approve or reject the claim; it prepares explainable evidence so the human decision is faster and safer.”

## Likely interview questions

**Why not only OCR?**  
OCR gives text. Claim verification also needs document classification, structured fields, confidence, missing-document rules, cross-document consistency, evidence and human review.

**How do you handle low-confidence extraction?**  
Fields below the confidence threshold are marked `needs_review`, shown with evidence, and the reviewer can approve or correct them. Corrections are audit-logged.

**How do you avoid false fraud claims?**  
Tamper outputs are labelled risk signals, not proof. The system shows the reason and evidence, and a human reviewer decides.

**How would this scale in production?**  
Move files to encrypted object storage, metadata to Postgres, add authentication/RBAC, queue-based OCR workers, insurer-specific rule templates and monitoring for extraction confidence and reviewer overrides.

**What are the current limitations?**  
The demo uses synthetic documents, keyword classification and regex extraction; OCR itself is a real local PP-OCR/ONNX model, measured on synthetic clean/degraded/scanned documents. Real insurer layouts still need labelled training/validation data and layout-aware models.
