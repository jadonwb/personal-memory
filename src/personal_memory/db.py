"""SQLite database initialization with WAL, FTS5, and sqlite-vec."""

from __future__ import annotations

import os
import sqlite3
import stat
from pathlib import Path

from .embeddings import DEFAULT_EMBEDDING_DIM, DEFAULT_EMBEDDING_MODEL

SCHEMA_VERSION = "1"

VALID_CATEGORIES = (
    "profile",
    "preference",
    "interest",
    "curiosity",
    "project",
    "fact",
    "temporary",
)

VALID_STATUSES = ("active", "superseded", "archived")


def default_db_path() -> Path:
    override = os.environ.get("PERSONAL_MEMORY_DB")
    if override:
        return Path(override).expanduser()
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else Path.home() / ".local" / "share"
    return base / "personal-memory" / "memory.db"


def ensure_private_permissions(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(db_path.parent, stat.S_IRWXU)
    except OSError:
        pass
    if db_path.exists():
        try:
            os.chmod(db_path, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass


def connect(
    db_path: Path | str | None = None,
    *,
    load_vec: bool = True,
    read_only: bool = False,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else default_db_path()
    if read_only:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
    else:
        ensure_private_permissions(path)
        conn = sqlite3.connect(path, timeout=5.0)
        ensure_private_permissions(path)

    conn.row_factory = sqlite3.Row

    if load_vec:
        import sqlite_vec

        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)

    if not read_only:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        init_schema(
            conn,
            load_vec=load_vec,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
        )
        ensure_private_permissions(path)
    else:
        conn.execute("PRAGMA busy_timeout=5000")

    return conn


def init_schema(
    conn: sqlite3.Connection,
    *,
    load_vec: bool = True,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
) -> None:
    categories_sql = ", ".join(f"'{c}'" for c in VALID_CATEGORIES)
    statuses_sql = ", ".join(f"'{s}'" for s in VALID_STATUSES)

    conn.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS memories (
            id TEXT UNIQUE NOT NULL,
            content TEXT NOT NULL,
            category TEXT NOT NULL CHECK (category IN ({categories_sql})),
            scope TEXT NOT NULL DEFAULT 'personal',
            importance INTEGER NOT NULL DEFAULT 3 CHECK (importance BETWEEN 1 AND 5),
            status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ({statuses_sql})),
            superseded_by TEXT REFERENCES memories(id),
            tags TEXT NOT NULL DEFAULT '[]',
            source_session_id TEXT,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL,
            last_accessed_at INTEGER,
            valid_until INTEGER
        );

        CREATE INDEX IF NOT EXISTS idx_memories_scope_status
            ON memories(scope, status, category);
        CREATE INDEX IF NOT EXISTS idx_memories_updated
            ON memories(updated_at DESC);

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            content,
            tags,
            category,
            content='memories',
            content_rowid='rowid',
            tokenize='porter unicode61'
        );

        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content, tags, category)
            VALUES (new.rowid, new.content, new.tags, new.category);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, tags, category)
            VALUES ('delete', old.rowid, old.content, old.tags, old.category);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, tags, category)
            VALUES ('delete', old.rowid, old.content, old.tags, old.category);
            INSERT INTO memories_fts(rowid, content, tags, category)
            VALUES (new.rowid, new.content, new.tags, new.category);
        END;
        """
    )

    if load_vec:
        conn.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
                memory_id TEXT PRIMARY KEY,
                embedding float[{int(embedding_dim)}] distance_metric=cosine
            )
            """
        )

    conn.execute(
        "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
        (SCHEMA_VERSION,),
    )
    conn.execute(
        "INSERT OR IGNORE INTO meta(key, value) VALUES ('embedding_model', ?)",
        (embedding_model,),
    )
    conn.execute(
        "INSERT OR IGNORE INTO meta(key, value) VALUES ('embedding_dim', ?)",
        (str(int(embedding_dim)),),
    )
    conn.commit()
