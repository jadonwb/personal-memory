"""Command-line interface for personal-memory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .db import VALID_CATEGORIES
from .store import MemoryStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="personal-memory",
        description="Local-first personal semantic memory MCP server and CLI.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Path to SQLite database (defaults to $XDG_DATA_HOME/personal-memory/memory.db).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("mcp", help="Run the stdio MCP server.")

    p_profile = sub.add_parser("profile", help="Print the compact Core Profile Card.")
    p_profile.add_argument("--scope", default="personal")
    p_profile.add_argument("--max-chars", type=int, default=1600)

    p_remember = sub.add_parser("remember", help="Store a memory directly from the CLI.")
    p_remember.add_argument("content", help="Memory text.")
    p_remember.add_argument("--category", choices=VALID_CATEGORIES, default="fact")
    p_remember.add_argument("--importance", type=int, default=3)
    p_remember.add_argument("--scope", default="personal")
    p_remember.add_argument("--tag", action="append", dest="tags", default=[])
    p_remember.add_argument("--force", action="store_true")

    p_search = sub.add_parser("search", help="Run hybrid semantic + lexical search.")
    p_search.add_argument("query", help="Search query.")
    p_search.add_argument("--limit", type=int, default=8)
    p_search.add_argument("--scope", default="personal")
    p_search.add_argument("--category", action="append", dest="categories", default=None)
    p_search.add_argument("--include-archived", action="store_true")

    p_list = sub.add_parser("list", help="List stored memories.")
    p_list.add_argument("--scope", default="personal")
    p_list.add_argument("--category", choices=VALID_CATEGORIES, default=None)
    p_list.add_argument("--status", default="active")
    p_list.add_argument("--limit", type=int, default=50)

    p_forget = sub.add_parser("forget", help="Archive a memory by ID.")
    p_forget.add_argument("memory_id")

    p_export = sub.add_parser("export", help="Export memories to Markdown or JSON.")
    p_export.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_export.add_argument("--scope", default=None)
    p_export.add_argument("--include-archived", action="store_true")
    p_export.add_argument("--out", type=Path, default=None)

    sub.add_parser("reindex", help="Recompute all vector embeddings with the current model.")
    sub.add_parser("stats", help="Print database counts and metadata.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "mcp":
        from .mcp_server import run_stdio

        run_stdio(db_path=args.db)
        return 0

    store = MemoryStore(db_path=args.db)

    if args.command == "profile":
        card = store.profile(scope=args.scope, max_chars=args.max_chars)
        if card:
            sys.stdout.write(card + "\n")
        return 0

    if args.command == "remember":
        res = store.remember(
            args.content,
            category=args.category,
            tags=args.tags,
            importance=args.importance,
            scope=args.scope,
            force=args.force,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "search":
        res = store.search(
            args.query,
            limit=args.limit,
            categories=args.categories,
            scope=args.scope,
            include_archived=args.include_archived,
            touch_accessed=False,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "list":
        status = None if args.status == "all" else args.status
        scope = None if args.scope == "all" else args.scope
        res = store.list_memories(scope=scope, category=args.category, status=status, limit=args.limit)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "forget":
        res = store.forget(args.memory_id)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "export":
        output = (
            store.export_markdown(scope=args.scope, include_archived=args.include_archived)
            if args.format == "markdown"
            else store.export_json(scope=args.scope, include_archived=args.include_archived)
        )
        if args.out is not None:
            args.out.write_text(output, encoding="utf-8")
        else:
            sys.stdout.write(output)
        return 0

    if args.command == "reindex":
        res = store.reindex()
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "stats":
        print(json.dumps(store.stats(), indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
