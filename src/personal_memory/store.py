"""Core personal memory operations: hybrid RRF search, dedup, supersession, decay."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import struct
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .db import (
    VALID_CATEGORIES,
    connect,
    default_db_path,
)
from .embeddings import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    Embedder,
    FastEmbedProvider,
)
from .secrets import assert_no_secrets

RRF_K = 60
DEDUP_SIMILARITY_THRESHOLD = 0.88
# Calibrated for BAAI/bge-small-en-v1.5, where unrelated English sentences
# typically cluster around 0.35-0.48 cosine similarity while related paraphrases
# score >= 0.57. FTS5 keyword matches still pass regardless of vector score.
MIN_VECTOR_SIMILARITY = 0.55
NON_DECAYING_CATEGORIES = frozenset({"profile", "preference", "fact"})
GENTLE_DECAY_CATEGORIES = frozenset({"interest", "curiosity", "project"})
PROFILE_PRIMARY_CATEGORIES = ("profile", "preference")
PROFILE_SECONDARY_CATEGORIES = ("project", "interest", "curiosity")


def now_ms() -> int:
    return int(time.time() * 1000)


def serialize_vec(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def sanitize_fts_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    useful = [t for t in tokens if len(t) >= 2]
    chosen = useful or tokens
    if not chosen:
        return ""
    return " OR ".join(f'"{tok}"' for tok in chosen[:16])


def _normalize_tags(tags: Sequence[str] | None) -> list[str]:
    if not tags:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in tags:
        tag = str(raw).strip().lower()
        if tag and tag not in seen:
            seen.add(tag)
            cleaned.append(tag)
    return cleaned


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    tags_raw = row["tags"]
    try:
        tags = json.loads(tags_raw) if isinstance(tags_raw, str) else []
    except json.JSONDecodeError:
        tags = []
    return {
        "id": row["id"],
        "content": row["content"],
        "category": row["category"],
        "scope": row["scope"],
        "importance": row["importance"],
        "status": row["status"],
        "superseded_by": row["superseded_by"],
        "tags": tags,
        "source_session_id": row["source_session_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "last_accessed_at": row["last_accessed_at"],
        "valid_until": row["valid_until"],
    }


def _category_recency_multiplier(category: str, updated_at: int, current_ms: int) -> float:
    if category in NON_DECAYING_CATEGORIES:
        return 1.0
    age_days = max(0.0, (current_ms - updated_at) / 86_400_000.0)
    if category in GENTLE_DECAY_CATEGORIES:
        return 0.85 + 0.15 * math.exp(-age_days / 90.0)
    return 0.80 + 0.20 * math.exp(-age_days / 14.0)


def _format_iso(ts_ms: int | None) -> str:
    if not ts_ms:
        return ""
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


class MemoryStore:
    """High-level interface over the local SQLite personal memory database."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        embedder: Embedder | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_db_path()
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = FastEmbedProvider(
                model_name=DEFAULT_EMBEDDING_MODEL,
                dim=DEFAULT_EMBEDDING_DIM,
            )
        return self._embedder

    def _connect(self, *, load_vec: bool = True, read_only: bool = False) -> sqlite3.Connection:
        model_name = self._embedder.model_name if self._embedder else DEFAULT_EMBEDDING_MODEL
        dim = self._embedder.dim if self._embedder else DEFAULT_EMBEDDING_DIM
        return connect(
            self.db_path,
            load_vec=load_vec,
            read_only=read_only,
            embedding_model=model_name,
            embedding_dim=dim,
        )

    def _validate_inputs(
        self,
        *,
        content: str,
        category: str,
        importance: int,
        tags: Sequence[str],
    ) -> None:
        if not content or not content.strip():
            raise ValueError("Memory content cannot be empty.")
        if category not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category '{category}'. Choose one of: {', '.join(VALID_CATEGORIES)}."
            )
        if not (1 <= int(importance) <= 5):
            raise ValueError("Importance must be between 1 and 5.")
        assert_no_secrets(content, *tags)

    def remember(
        self,
        content: str,
        *,
        category: str = "fact",
        tags: Sequence[str] | None = None,
        importance: int = 3,
        scope: str = "personal",
        valid_until: int | None = None,
        source_session_id: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        cleaned = content.strip()
        norm_tags = _normalize_tags(tags)
        self._validate_inputs(
            content=cleaned,
            category=category,
            importance=importance,
            tags=norm_tags,
        )

        vec = self.embedder.embed_document(cleaned)
        vec_bytes = serialize_vec(vec)
        ts = now_ms()

        with self._connect(load_vec=True) as conn:
            if not force:
                dup = self._find_duplicate(conn, vec_bytes, scope=scope, current_ms=ts)
                if dup is not None:
                    existing, similarity = dup
                    return {
                        "status": "duplicate_candidate",
                        "similarity": round(similarity, 4),
                        "existing": existing,
                        "hint": (
                            "A very similar active memory already exists. Call memory_update "
                            "with existing.id to refine or supersede it, or call "
                            "memory_remember with force=true to keep both."
                        ),
                    }

            memory_id = uuid.uuid4().hex[:12]
            conn.execute(
                """
                INSERT INTO memories (
                    id, content, category, scope, importance, status, superseded_by,
                    tags, source_session_id, created_at, updated_at, last_accessed_at, valid_until
                )
                VALUES (?, ?, ?, ?, ?, 'active', NULL, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    memory_id,
                    cleaned,
                    category,
                    scope,
                    int(importance),
                    json.dumps(norm_tags),
                    source_session_id,
                    ts,
                    ts,
                    valid_until,
                ),
            )
            conn.execute(
                "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
                (memory_id, vec_bytes),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            return {"status": "stored", "memory": _row_to_dict(row)}

    def _find_duplicate(
        self,
        conn: sqlite3.Connection,
        vec_bytes: bytes,
        *,
        scope: str,
        current_ms: int,
    ) -> tuple[dict[str, Any], float] | None:
        rows = conn.execute(
            """
            SELECT memory_id, distance
            FROM memories_vec
            WHERE embedding MATCH ?
              AND k = 5
            ORDER BY distance
            """,
            (vec_bytes,),
        ).fetchall()
        for row in rows:
            similarity = 1.0 - float(row["distance"])
            if similarity < DEDUP_SIMILARITY_THRESHOLD:
                continue
            mem = conn.execute(
                """
                SELECT * FROM memories
                WHERE id = ?
                  AND scope = ?
                  AND status = 'active'
                  AND (valid_until IS NULL OR valid_until > ?)
                """,
                (row["memory_id"], scope, current_ms),
            ).fetchone()
            if mem is not None:
                return _row_to_dict(mem), similarity
        return None

    def update(
        self,
        memory_id: str,
        content: str,
        *,
        category: str | None = None,
        tags: Sequence[str] | None = None,
        importance: int | None = None,
        valid_until: int | None = None,
        source_session_id: str | None = None,
    ) -> dict[str, Any]:
        cleaned = content.strip()
        ts = now_ms()

        with self._connect(load_vec=True) as conn:
            old = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if old is None:
                raise KeyError(f"Memory '{memory_id}' not found.")

            old_dict = _row_to_dict(old)
            next_category = category if category is not None else old_dict["category"]
            next_tags = _normalize_tags(tags) if tags is not None else old_dict["tags"]
            next_importance = int(importance) if importance is not None else int(old_dict["importance"])
            next_valid_until = valid_until if valid_until is not None else old_dict["valid_until"]
            next_session = (
                source_session_id if source_session_id is not None else old_dict["source_session_id"]
            )

            self._validate_inputs(
                content=cleaned,
                category=next_category,
                importance=next_importance,
                tags=next_tags,
            )

            vec_bytes = serialize_vec(self.embedder.embed_document(cleaned))
            new_id = uuid.uuid4().hex[:12]

            conn.execute(
                """
                INSERT INTO memories (
                    id, content, category, scope, importance, status, superseded_by,
                    tags, source_session_id, created_at, updated_at, last_accessed_at, valid_until
                )
                VALUES (?, ?, ?, ?, ?, 'active', NULL, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    new_id,
                    cleaned,
                    next_category,
                    old_dict["scope"],
                    next_importance,
                    json.dumps(next_tags),
                    next_session,
                    ts,
                    ts,
                    next_valid_until,
                ),
            )
            conn.execute(
                """
                UPDATE memories
                SET status = 'superseded', superseded_by = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_id, ts, memory_id),
            )
            conn.execute("DELETE FROM memories_vec WHERE memory_id = ?", (memory_id,))
            conn.execute(
                "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
                (new_id, vec_bytes),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (new_id,)).fetchone()
            return {
                "status": "updated",
                "superseded_id": memory_id,
                "memory": _row_to_dict(row),
            }

    def forget(self, memory_id: str) -> dict[str, Any]:
        ts = now_ms()
        with self._connect(load_vec=True) as conn:
            row = conn.execute("SELECT id, status FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if row is None:
                raise KeyError(f"Memory '{memory_id}' not found.")
            conn.execute(
                "UPDATE memories SET status = 'archived', updated_at = ? WHERE id = ?",
                (ts, memory_id),
            )
            conn.execute("DELETE FROM memories_vec WHERE memory_id = ?", (memory_id,))
            conn.commit()
            return {"status": "archived", "id": memory_id}

    def search(
        self,
        query: str,
        *,
        limit: int = 8,
        categories: Sequence[str] | None = None,
        scope: str = "personal",
        include_archived: bool = False,
        touch_accessed: bool = True,
    ) -> list[dict[str, Any]]:
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        if categories:
            for cat in categories:
                if cat not in VALID_CATEGORIES:
                    raise ValueError(f"Invalid category '{cat}'.")

        ts = now_ms()
        query_vec = serialize_vec(self.embedder.embed_query(cleaned_query))
        fts_expr = sanitize_fts_query(cleaned_query)

        with self._connect(load_vec=True) as conn:
            vec_rows = conn.execute(
                """
                SELECT memory_id, distance
                FROM memories_vec
                WHERE embedding MATCH ?
                  AND k = 25
                ORDER BY distance
                """,
                (query_vec,),
            ).fetchall()

            vec_ranks: dict[str, int] = {}
            vec_sims: dict[str, float] = {}
            rank_idx = 0
            for r in vec_rows:
                sim = max(0.0, 1.0 - float(r["distance"]))
                if sim < MIN_VECTOR_SIMILARITY:
                    continue
                rank_idx += 1
                mid = str(r["memory_id"])
                vec_ranks[mid] = rank_idx
                vec_sims[mid] = sim

            fts_ranks: dict[str, int] = {}
            if fts_expr:
                clauses = ["m.scope = ?"]
                params: list[Any] = [fts_expr, scope]
                if not include_archived:
                    clauses.append("m.status = 'active'")
                    clauses.append("(m.valid_until IS NULL OR m.valid_until > ?)")
                    params.append(ts)
                if categories:
                    placeholders = ", ".join("?" for _ in categories)
                    clauses.append(f"m.category IN ({placeholders})")
                    params.extend(categories)

                fts_sql = f"""
                    SELECT m.id, bm25(memories_fts) AS rank_score
                    FROM memories_fts
                    JOIN memories m ON m.rowid = memories_fts.rowid
                    WHERE memories_fts MATCH ?
                      AND {' AND '.join(clauses)}
                    ORDER BY rank_score
                    LIMIT 25
                """
                fts_rows = conn.execute(fts_sql, params).fetchall()
                for idx, r in enumerate(fts_rows, start=1):
                    fts_ranks[str(r["id"])] = idx

            candidate_ids = list(dict.fromkeys([*vec_ranks.keys(), *fts_ranks.keys()]))
            if not candidate_ids:
                return []

            placeholders = ", ".join("?" for _ in candidate_ids)
            filter_clauses = [f"id IN ({placeholders})", "scope = ?"]
            fetch_params: list[Any] = [*candidate_ids, scope]
            if not include_archived:
                filter_clauses.append("status = 'active'")
                filter_clauses.append("(valid_until IS NULL OR valid_until > ?)")
                fetch_params.append(ts)
            if categories:
                cat_placeholders = ", ".join("?" for _ in categories)
                filter_clauses.append(f"category IN ({cat_placeholders})")
                fetch_params.extend(categories)

            fetched = conn.execute(
                f"SELECT * FROM memories WHERE {' AND '.join(filter_clauses)}",
                fetch_params,
            ).fetchall()

            results: list[dict[str, Any]] = []
            for row in fetched:
                item = _row_to_dict(row)
                mid = item["id"]
                rrf = 0.0
                matched_by: list[str] = []
                if mid in vec_ranks:
                    rrf += 1.0 / (RRF_K + vec_ranks[mid])
                    matched_by.append("vector")
                if mid in fts_ranks:
                    rrf += 1.0 / (RRF_K + fts_ranks[mid])
                    matched_by.append("fts")

                importance_weight = 1.0 + 0.08 * (item["importance"] - 3)
                recency_weight = _category_recency_multiplier(
                    item["category"],
                    item["updated_at"],
                    ts,
                )
                score = rrf * importance_weight * recency_weight
                item["score"] = round(score, 6)
                item["similarity"] = round(vec_sims[mid], 4) if mid in vec_sims else None
                item["matched_by"] = matched_by
                results.append(item)

            results.sort(key=lambda entry: entry["score"], reverse=True)
            top = results[: max(1, int(limit))]

            if touch_accessed and top:
                conn.executemany(
                    "UPDATE memories SET last_accessed_at = ? WHERE id = ?",
                    [(ts, entry["id"]) for entry in top],
                )
                conn.commit()

            return top

    def profile(
        self,
        *,
        scope: str = "personal",
        max_chars: int = 1600,
        max_items: int = 18,
    ) -> str:
        """Render the compact Core Profile Card using SQLite only (no ONNX load)."""
        if not self.db_path.exists():
            return ""
        ts = now_ms()
        with self._connect(load_vec=False, read_only=True) as conn:
            primary_rows = conn.execute(
                """
                SELECT * FROM memories
                WHERE scope = ?
                  AND status = 'active'
                  AND category IN ('profile', 'preference')
                  AND (valid_until IS NULL OR valid_until > ?)
                ORDER BY importance DESC, updated_at DESC
                LIMIT ?
                """,
                (scope, ts, max_items),
            ).fetchall()

            remaining = max(0, max_items - len(primary_rows))
            secondary_rows: list[sqlite3.Row] = []
            if remaining > 0:
                secondary_rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE scope = ?
                      AND status = 'active'
                      AND category IN ('project', 'interest', 'curiosity')
                      AND importance >= 3
                      AND (valid_until IS NULL OR valid_until > ?)
                    ORDER BY importance DESC, updated_at DESC
                    LIMIT ?
                    """,
                    (scope, ts, remaining),
                ).fetchall()

        if not primary_rows and not secondary_rows:
            return ""

        grouped: dict[str, list[str]] = {
            "Profile": [],
            "Preferences": [],
            "Active projects & interests": [],
        }
        for row in primary_rows:
            target = "Profile" if row["category"] == "profile" else "Preferences"
            grouped[target].append(f"- {row['content']}")
        for row in secondary_rows:
            grouped["Active projects & interests"].append(f"- {row['content']}")

        sections: list[str] = []
        total_chars = 0
        for heading, bullets in grouped.items():
            if not bullets:
                continue
            header = f"### {heading}\n"
            lines: list[str] = []
            for bullet in bullets:
                projected = total_chars + len(header) + sum(len(l) + 1 for l in lines) + len(bullet) + 1
                if projected > max_chars:
                    break
                lines.append(bullet)
            if lines:
                block = header + "\n".join(lines)
                sections.append(block)
                total_chars += len(block) + 2

        return "\n\n".join(sections).strip()

    def list_memories(
        self,
        *,
        scope: str | None = "personal",
        category: str | None = None,
        status: str | None = "active",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        if category is not None:
            clauses.append("category = ?")
            params.append(category)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._connect(load_vec=False, read_only=True) as conn:
            rows = conn.execute(
                f"SELECT * FROM memories {where} ORDER BY updated_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def export_markdown(self, *, scope: str | None = None, include_archived: bool = False) -> str:
        if not self.db_path.exists():
            return "# Personal Memory Export\n\nNo memories stored yet.\n"
        status = None if include_archived else "active"
        items = self.list_memories(scope=scope, status=status, limit=10_000)
        if not items:
            return "# Personal Memory Export\n\nNo matching memories.\n"

        by_cat: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            by_cat.setdefault(item["category"], []).append(item)

        lines = ["# Personal Memory Export", ""]
        for cat in VALID_CATEGORIES:
            entries = by_cat.get(cat)
            if not entries:
                continue
            lines.append(f"## {cat.capitalize()}")
            lines.append("")
            for entry in entries:
                tags_suffix = f" `[{', '.join(entry['tags'])}]`" if entry["tags"] else ""
                date_str = _format_iso(entry["updated_at"])
                status_suffix = f" ({entry['status']})" if entry["status"] != "active" else ""
                lines.append(
                    f"- **{entry['id']}** ({date_str}, imp={entry['importance']}{status_suffix}): "
                    f"{entry['content']}{tags_suffix}"
                )
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def export_json(self, *, scope: str | None = None, include_archived: bool = False) -> str:
        status = None if include_archived else "active"
        items = self.list_memories(scope=scope, status=status, limit=10_000)
        return json.dumps(items, indent=2) + "\n"

    def reindex(self) -> dict[str, Any]:
        """Recompute all sqlite-vec embeddings for active memories using the current embedder."""
        dim = self.embedder.dim
        model_name = self.embedder.model_name
        with self._connect(load_vec=True) as conn:
            rows = conn.execute(
                "SELECT id, content FROM memories WHERE status = 'active'"
            ).fetchall()
            conn.execute("DROP TABLE IF EXISTS memories_vec")
            conn.execute(
                f"""
                CREATE VIRTUAL TABLE memories_vec USING vec0(
                    memory_id TEXT PRIMARY KEY,
                    embedding float[{int(dim)}] distance_metric=cosine
                )
                """
            )
            for row in rows:
                vec_bytes = serialize_vec(self.embedder.embed_document(row["content"]))
                conn.execute(
                    "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
                    (row["id"], vec_bytes),
                )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_model', ?)",
                (model_name,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_dim', ?)",
                (str(int(dim)),),
            )
            conn.commit()
        return {"reindexed": len(rows), "embedding_model": model_name, "embedding_dim": dim}

    def stats(self) -> dict[str, Any]:
        if not self.db_path.exists():
            return {
                "db_path": str(self.db_path),
                "exists": False,
                "total": 0,
                "by_status": {},
                "by_category_active": {},
            }
        with self._connect(load_vec=False, read_only=True) as conn:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            by_status = dict(
                conn.execute("SELECT status, COUNT(*) FROM memories GROUP BY status").fetchall()
            )
            by_cat = dict(
                conn.execute(
                    "SELECT category, COUNT(*) FROM memories WHERE status = 'active' GROUP BY category"
                ).fetchall()
            )
        return {
            "db_path": str(self.db_path),
            "exists": True,
            "size_bytes": self.db_path.stat().st_size,
            "meta": meta,
            "total": total,
            "by_status": by_status,
            "by_category_active": by_cat,
        }
