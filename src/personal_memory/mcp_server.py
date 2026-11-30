"""Stdio MCP server exposing local personal memory tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from .store import MemoryStore


def build_mcp_server(db_path: Path | str | None = None, store: MemoryStore | None = None) -> MCPServer:
    mem = store or MemoryStore(db_path=db_path)
    mcp = MCPServer("personal-memory")

    @mcp.tool()
    def memory_remember(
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
        so you can call memory_update instead of creating duplicates.
        """
        return mem.remember(
            content,
            category=category,
            tags=tags,
            importance=importance,
            scope=scope,
            valid_until=valid_until,
            source_session_id=source_session_id,
            force=force,
        )

    @mcp.tool()
    def memory_search(
        query: str,
        limit: int = 8,
        categories: list[str] | None = None,
        scope: str = "personal",
        include_archived: bool = False,
    ) -> list[dict[str, Any]]:
        """Search stored personal memories using hybrid semantic vector + full-text (FTS5) ranking."""
        return mem.search(
            query,
            limit=limit,
            categories=categories,
            scope=scope,
            include_archived=include_archived,
        )

    @mcp.tool()
    def memory_update(
        memory_id: str,
        content: str,
        category: str | None = None,
        tags: list[str] | None = None,
        importance: int | None = None,
        valid_until: int | None = None,
        source_session_id: str | None = None,
    ) -> dict[str, Any]:
        """Supersede an existing memory with updated content while preserving audit history."""
        return mem.update(
            memory_id,
            content,
            category=category,
            tags=tags,
            importance=importance,
            valid_until=valid_until,
            source_session_id=source_session_id,
        )

    @mcp.tool()
    def memory_forget(memory_id: str) -> dict[str, Any]:
        """Archive (soft-delete) a stored memory so it is excluded from retrieval and the profile card."""
        return mem.forget(memory_id)

    @mcp.tool()
    def memory_profile(scope: str = "personal", max_chars: int = 1600) -> str:
        """Return the compact pinned Core Profile Card of active user profile, preferences, and ongoing interests."""
        return mem.profile(scope=scope, max_chars=max_chars)

    return mcp


def run_stdio(db_path: Path | str | None = None) -> None:
    server = build_mcp_server(db_path=db_path)
    server.run(transport="stdio")
