from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DB_PATH


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ClaimStore:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS claims (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL,
                    status TEXT NOT NULL, readiness_score INTEGER NOT NULL, risk_level TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, payload TEXT NOT NULL
                )""")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, claim_id TEXT NOT NULL,
                    action TEXT NOT NULL, details TEXT NOT NULL, created_at TEXT NOT NULL
                )""")

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        now = _now()
        payload["created_at"] = now
        payload["updated_at"] = now
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO claims VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (payload["id"], payload["title"], payload["source"], payload["status"],
                 payload["readiness_score"], payload["risk_level"], now, now, json.dumps(payload)),
            )
        self.audit(payload["id"], "claim_analyzed", f"Analyzed {payload['summary']['document_count']} documents from {payload['source']}.")
        return payload

    def get(self, claim_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT payload FROM claims WHERE id = ?", (claim_id,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def list(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT payload FROM claims ORDER BY created_at DESC").fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def save(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload["updated_at"] = _now()
        # Recompute lightweight status after review actions without hiding original checks.
        unresolved_fail = [c for c in payload["checks"] if c["status"] == "fail" and not c.get("resolved")]
        unresolved_review = [c for c in payload["checks"] if c["status"] == "needs_review" and not c.get("resolved")]
        if payload["summary"].get("missing_groups") and unresolved_fail:
            payload["status"] = "incomplete"
        elif unresolved_fail or unresolved_review:
            payload["status"] = "needs_human_review"
        else:
            payload["status"] = "ready_for_human_decision"
        with self._connect() as conn:
            conn.execute(
                "UPDATE claims SET status=?, readiness_score=?, risk_level=?, updated_at=?, payload=? WHERE id=?",
                (payload["status"], payload["readiness_score"], payload["risk_level"],
                 payload["updated_at"], json.dumps(payload), payload["id"]),
            )
        return payload

    def delete(self, claim_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM claims WHERE id = ?", (claim_id,))
            conn.execute("DELETE FROM audit_log WHERE claim_id = ?", (claim_id,))
            return cursor.rowcount > 0

    def audit(self, claim_id: str, action: str, details: str) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO audit_log (claim_id, action, details, created_at) VALUES (?, ?, ?, ?)",
                         (claim_id, action, details[:1000], _now()))

    def audit_log(self, claim_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT action, details, created_at FROM audit_log WHERE claim_id=? ORDER BY id", (claim_id,)
            ).fetchall()
        return [dict(row) for row in rows]
