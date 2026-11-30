"""Stdio MCP server exposing local personal memory tools."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from .store import MemoryStore


def _iso_date(ts_ms: int | None) -> str:
    if not ts_ms:
        return ""
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _compact_memory(item: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": item["id"],
        "content": item["content"],
        "category": item["category"],
        "updated": _iso_date(item.get("updated_at")),
    }
    tags = item.get("tags")
    if tags:
        out["tags"] = tags
    return out


def build_mcp_server(db_path: Path | str | None = None, store: MemoryStore | None = None) -> MCPServer:
    mem = store or MemoryStore(db_path=db_path)
    mcp = MCPServer("personal-memory")

    @mcp.tool()
    def remember(
        content: str,
        category: str = "fact",
        tags: list[str] | None = None,
        importance: int = 3,
        scope: str = "personal",
        valid_until: int | None = None,
        source_session_id: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Store a durable personal memory (preference, profile fact, interest, curiosity, project, or temporary note).

        Categories: profile, preference, interest, curiosity, project, fact, temporary.
        Importance: 1 (low) to 5 (core/pinned). Never pass secrets, keys, or passwords.
        If a very similar active memory already exists, returns duplicate_candidate with its ID
        so you can call update instead of creating duplicates.
        """
        res = mem.remember(
            content,
            category=category,
            tags=tags,
            importance=importance,
            scope=scope,
            valid_until=valid_until,
            source_session_id=source_session_id,
            force=force,
        )
        if res["status"] == "duplicate_candidate":
            return {
                "status": "duplicate_candidate",
                "existing": _compact_memory(res["existing"]),
                "hint": res["hint"],
            }
        return {"status": "stored", **_compact_memory(res["memory"])}

    @mcp.tool()
    def search(
        query: str,
        limit: int = 8,
        categories: list[str] | None = None,
        scope: str = "personal",
        include_archived: bool = False,
    ) -> list[dict[str, Any]]:
        """Search stored personal memories using hybrid semantic vector + full-text (FTS5) ranking."""
        hits = mem.search(
            query,
            limit=limit,
            categories=categories,
            scope=scope,
            include_archived=include_archived,
        )
        return [_compact_memory(hit) for hit in hits]

    @mcp.tool()
    def update(
        memory_id: str,
        content: str,
        category: str | None = None,
        tags: list[str] | None = None,
        importance: int | None = None,
        valid_until: int | None = None,
        source_session_id: str | None = None,
    ) -> dict[str, Any]:
        """Supersede an existing memory with updated content while preserving audit history."""
        res = mem.update(
            memory_id,
            content,
            category=category,
            tags=tags,
            importance=importance,
            valid_until=valid_until,
            source_session_id=source_session_id,
        )
        return {
            "status": "updated",
            "superseded_id": res["superseded_id"],
            **_compact_memory(res["memory"]),
        }

    @mcp.tool()
    def forget(memory_id: str) -> dict[str, Any]:
        """Archive (soft-delete) a stored memory so it is excluded from retrieval and the profile card."""
        return mem.forget(memory_id)

    @mcp.tool()
    def profile(scope: str = "personal", max_chars: int = 1600) -> str:
        """Return the compact pinned Core Profile Card of active user profile, preferences, and ongoing interests."""
        return mem.profile(scope=scope, max_chars=max_chars)

    return mcp


def run_stdio(db_path: Path | str | None = None) -> None:
    server = build_mcp_server(db_path=db_path)
    server.run(transport="stdio")
