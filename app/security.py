from __future__ import annotations
import re
from pathlib import Path

SENSITIVE_FIELDS = {"account_number", "id_number", "policy_number", "certificate_number"}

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
    if field in {"policy_number", "certificate_number"}:
        compact = re.sub(r"\s+", "", value)
        return f"{compact[:3]}••••{compact[-3:]}" if len(compact) > 6 else "••••"
    return value

def mask_text(text: str) -> str:
    """Mask long digit sequences in snippets/previews."""
    def repl(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return f"••••{digits[-4:]}" if len(digits) >= 4 else "••••"
    text = re.sub(r"(?<!\d)(?:\d[ -]?){8,}\d(?!\d)", repl, text)
    # Alphanumeric certificate/registration identifiers are not caught by the
    # digit rule above; mask the value when it follows a known label.
    def labelled_repl(match: re.Match[str]) -> str:
        return f"{match.group(1)}{mask_value('certificate_number', match.group(2))}"

    return re.sub(
        r"(?i)\b((?:(?:certificate|registration|udid)\s+(?:number|no\.?|id)\s*[:\-]?\s*|certificate\s*[:\-]\s*))"
        r"([A-Za-z0-9][A-Za-z0-9\-/]{5,})",
        labelled_repl,
        text,
    )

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
