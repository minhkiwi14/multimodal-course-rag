"""SQLite Parent Document Store (db_text) for Parent-Child / Multi-Vector RAG.

Separates full parent content (1,200-char chunks, atomic tables, or image+caption
assets) from lightweight child search vectors stored in Qdrant (db_vector).
"""

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

_SCHEMA = """
CREATE TABLE IF NOT EXISTS parents (
    parent_id TEXT PRIMARY KEY,
    course TEXT NOT NULL DEFAULT '',
    year TEXT NOT NULL DEFAULT '',
    semester TEXT NOT NULL DEFAULT '',
    relative_path TEXT NOT NULL DEFAULT '',
    unit_type TEXT,
    unit_number INTEGER,
    labels TEXT NOT NULL DEFAULT '',
    asset_type TEXT NOT NULL DEFAULT 'text',
    asset_path TEXT,
    caption TEXT,
    text TEXT NOT NULL,
    extra_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_parents_course ON parents(course);
CREATE INDEX IF NOT EXISTS idx_parents_path ON parents(relative_path);
"""


class ParentStore:
    """Thread-safe lightweight SQLite key-value store for full parent chunks & assets."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ParentStore":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS n FROM parents").fetchone()
        return int(row["n"]) if row else 0

    def upsert_parents(self, records: Iterable[dict[str, Any]]) -> int:
        rows = []
        core_keys = {
            "chunk_id", "parent_id", "course", "year", "semester", "relative_path",
            "unit_type", "unit_number", "labels", "asset_type", "asset_path", "caption", "text",
        }
        for rec in records:
            pid = str(rec.get("parent_id") or rec.get("chunk_id") or "")
            if not pid:
                raise ValueError("Parent record requires parent_id or chunk_id")
            extra = {k: v for k, v in rec.items() if k not in core_keys}
            rows.append((
                pid,
                str(rec.get("course") or ""),
                str(rec.get("year") or ""),
                str(rec.get("semester") or ""),
                str(rec.get("relative_path") or ""),
                rec.get("unit_type"),
                rec.get("unit_number"),
                str(rec.get("labels") or ""),
                str(rec.get("asset_type") or "text"),
                rec.get("asset_path"),
                rec.get("caption"),
                str(rec.get("text") or ""),
                json.dumps(extra, ensure_ascii=False),
            ))
        if not rows:
            return 0
        with self._conn:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO parents (
                    parent_id, course, year, semester, relative_path, unit_type, unit_number,
                    labels, asset_type, asset_path, caption, text, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def get_parents(self, parent_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not parent_ids:
            return {}
        unique_ids = list(dict.fromkeys(parent_ids))
        results: dict[str, dict[str, Any]] = {}
        # Chunk SQLite IN clauses to stay safely below SQLITE_MAX_VARIABLE_NUMBER (999)
        for start in range(0, len(unique_ids), 500):
            batch = unique_ids[start:start + 500]
            placeholders = ",".join("?" for _ in batch)
            cursor = self._conn.execute(
                f"SELECT * FROM parents WHERE parent_id IN ({placeholders})",
                batch,
            )
            for row in cursor.fetchall():
                extra = json.loads(row["extra_json"] or "{}")
                item = {
                    **extra,
                    "chunk_id": row["parent_id"],
                    "parent_id": row["parent_id"],
                    "course": row["course"],
                    "year": row["year"],
                    "semester": row["semester"],
                    "relative_path": row["relative_path"],
                    "unit_type": row["unit_type"],
                    "unit_number": row["unit_number"],
                    "labels": row["labels"],
                    "asset_type": row["asset_type"],
                    "asset_path": row["asset_path"],
                    "caption": row["caption"],
                    "text": row["text"],
                }
                results[row["parent_id"]] = item
        return results
