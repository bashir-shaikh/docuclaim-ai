from __future__ import annotations
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DOCUCLAIM_DATA_DIR", BASE_DIR / "data"))
DB_PATH = Path(os.getenv("DOCUCLAIM_DB_PATH", DATA_DIR / "docuclaim.sqlite3"))
MAX_FILES = int(os.getenv("DOCUCLAIM_MAX_FILES", "10"))
MAX_FILE_BYTES = int(os.getenv("DOCUCLAIM_MAX_FILE_BYTES", str(5 * 1024 * 1024)))
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}
LOW_CONFIDENCE_THRESHOLD = 0.72
