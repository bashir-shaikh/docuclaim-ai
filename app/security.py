from __future__ import annotations
import re
from pathlib import Path

SENSITIVE_FIELDS = {"account_number", "id_number", "policy_number"}

def safe_filename(name: str) -> str:
    """Return a display-safe basename; uploaded files are never written by name."""
    base = Path(name or "document").name
    base = re.sub(r"[^A-Za-z0-9._ -]+", "_", base).strip(" .")
    return (base or "document")[:120]

def mask_value(field: str, value: str) -> str:
    value = str(value)
    if field in {"account_number", "id_number"}:
        digits = re.sub(r"\D", "", value)
        return f"••••{digits[-4:]}" if len(digits) >= 4 else "••••"
    if field == "policy_number" and len(value) > 6:
        return f"{value[:3]}••••{value[-3:]}"
    return value

def mask_text(text: str) -> str:
    """Mask long digit sequences in snippets/previews."""
    def repl(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return f"••••{digits[-4:]}" if len(digits) >= 4 else "••••"
    return re.sub(r"(?<!\d)(?:\d[ -]?){8,}\d(?!\d)", repl, text)

def validate_magic(filename: str, data: bytes) -> bool:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return data.startswith(b"%PDF")
    if ext == ".png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in {".jpg", ".jpeg"}:
        return data.startswith(b"\xff\xd8\xff")
    if ext == ".webp":
        return len(data) > 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    return False
