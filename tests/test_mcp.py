"""Tests for MCP tool registration, naming, and compact output payloads."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from personal_memory.mcp_server import build_mcp_server
from personal_memory.store import MemoryStore

from .test_store import DeterministicEmbedder


def _extract_payload(call_result) -> object:
    # mcp 2.x returns CallToolResult(content=[TextContent(text=...)]) or (content, structured)
    if isinstance(call_result, tuple):
        content, structured = call_result
        if structured is not None:
            return structured.get("result", structured) if isinstance(structured, dict) else structured
        items = content
    else:
        items = getattr(call_result, "content", call_result)
    if isinstance(items, list) and items:
        texts = [getattr(item, "text", str(item)) for item in items]
        if len(texts) == 1:
            try:
                return json.loads(texts[0])
            except json.JSONDecodeError:
                return texts[0]
        parsed = []
        for t in texts:
            try:
                parsed.append(json.loads(t))
            except json.JSONDecodeError:
                parsed.append(t)
        return parsed
    return items


def test_mcp_tools_roundtrip_and_compact_output(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "mcp.db", embedder=DeterministicEmbedder())
    server = build_mcp_server(store=store)

    async def exercise() -> None:
        tools = await server.list_tools()
        names = {tool.name for tool in tools}
        assert names == {"remember", "search", "update", "forget", "profile"}

        remember_res = _extract_payload(
            await server.call_tool(
                "remember",
                {
                    "content": "Likes analog film photography on Fuji cameras",
                    "category": "interest",
                    "tags": ["photography"],
                    "importance": 4,
                },
            )
        )
        assert isinstance(remember_res, dict)
        assert remember_res["status"] == "stored"
        assert set(remember_res.keys()) == {"status", "id", "content", "category", "updated", "tags"}

        profile_result = await server.call_tool("profile", {"scope": "personal"})
        assert "Fuji" in str(profile_result)

        search_raw = await server.call_tool("search", {"query": "camera lens", "limit": 5})
        search_payload = _extract_payload(search_raw)
        hits = search_payload if isinstance(search_payload, list) else [search_payload]
        assert len(hits) == 1
        hit = hits[0]
        assert set(hit.keys()) == {"id", "content", "category", "updated", "tags"}
        for hidden_field in (
            "scope",
            "status",
            "superseded_by",
            "source_session_id",
            "created_at",
            "updated_at",
            "last_accessed_at",
            "valid_until",
            "score",
            "similarity",
            "matched_by",
        ):
            assert hidden_field not in hit

    asyncio.run(exercise())
