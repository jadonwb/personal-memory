# personal-memory

Local-first personal semantic memory MCP server and CLI backed by SQLite
(`sqlite-vec` + `FTS5`) and CPU ONNX embeddings (`fastembed`, `BAAI/bge-small-en-v1.5`).

## Storage

- Default database: `${XDG_DATA_HOME:-$HOME/.local/share}/personal-memory/memory.db` (`0600`)
- Override with `PERSONAL_MEMORY_DB` or `--db <path>`.

## Install

```bash
uv tool install --python 3.13 -e ~/c/personal-memory
```

## Usage

```bash
personal-memory mcp
personal-memory profile
personal-memory remember "Prefers light-roast Ethiopian pour-over coffee" --category preference --importance 4
personal-memory search "coffee beans"
personal-memory export --format markdown
personal-memory stats
personal-memory reindex
```
