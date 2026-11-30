"""Tests for MCP tool registration and round-trip invocation."""

from __future__ import annotations

import asyncio
from pathlib import Path

from personal_memory.mcp_server import build_mcp_server
from personal_memory.store import MemoryStore

from .test_store import DeterministicEmbedder


def test_mcp_tools_roundtrip(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "mcp.db", embedder=DeterministicEmbedder())
    server = build_mcp_server(store=store)

    async def exercise() -> None:
        tools = await server.list_tools()
        names = {tool.name for tool in tools}
        assert names == {
            "memory_remember",
            "memory_search",
            "memory_update",
            "memory_forget",
            "memory_profile",
        }

        await server.call_tool(
            "memory_remember",
            {
                "content": "Likes analog film photography on Fuji cameras",
                "category": "interest",
                "importance": 4,
            },
        )
        profile_result = await server.call_tool("memory_profile", {"scope": "personal"})
        assert "Fuji" in str(profile_result)

        search_result = await server.call_tool(
            "memory_search",
            {"query": "camera lens", "limit": 5},
        )
        assert "Fuji" in str(search_result)

    asyncio.run(exercise())
