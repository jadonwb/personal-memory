"""Unit tests for MemoryStore (hybrid RRF, dedup, supersession, decay, profile, export)."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

import pytest

from personal_memory.embeddings import normalize
from personal_memory.secrets import SecretDetectedError
from personal_memory.store import MemoryStore, now_ms


class DeterministicEmbedder:
    """Fast, offline 384-dim semantic-bag embedder for deterministic unit tests."""

    model_name = "test/deterministic-384"
    dim = 384

    SYNONYM_GROUPS = (
        {"coffee", "espresso", "pourover", "roast", "beans", "ethiopian", "grinder"},
        {"camera", "photography", "film", "lens", "fuji", "analog"},
        {"cooking", "recipe", "pasta", "dough", "pizza", "italian"},
        {"linux", "hyprland", "neovim", "dotfiles", "chezmoi", "omarchy"},
        {"austin", "denver", "city", "moved", "lives"},
    )

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = [w.strip(".,!?;:'\"()[]{}").lower() for w in text.split()]
        for word in words:
            if not word:
                continue
            # Semantic cluster buckets (first 32 dims)
            for idx, group in enumerate(self.SYNONYM_GROUPS):
                if word in group:
                    vec[idx] += 3.0
            # Exact token hash buckets (remaining dims)
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            slot = 32 + (int.from_bytes(digest[:2], "little") % (self.dim - 32))
            vec[slot] += 1.0
        return normalize(vec)

    def embed_document(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture()
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(db_path=tmp_path / "memory.db", embedder=DeterministicEmbedder())


def test_db_permissions_and_basic_remember_search(store: MemoryStore) -> None:
    res = store.remember(
        "Prefers light-roast Ethiopian pour-over coffee.",
        category="preference",
        tags=["coffee"],
        importance=4,
    )
    assert res["status"] == "stored"
    mode = stat.S_IMODE(os.stat(store.db_path).st_mode)
    assert mode == 0o600

    # Semantic paraphrase match (no shared keyword with "espresso grinder")
    hits = store.search("espresso grinder beans")
    assert len(hits) == 1
    assert hits[0]["id"] == res["memory"]["id"]
    assert "vector" in hits[0]["matched_by"]

    # Lexical + vector hybrid match
    hits_exact = store.search("Ethiopian coffee")
    assert hits_exact[0]["id"] == res["memory"]["id"]
    assert set(hits_exact[0]["matched_by"]) == {"vector", "fts"}


def test_secret_rejection(store: MemoryStore) -> None:
    with pytest.raises(SecretDetectedError):
        store.remember("My token is ghp_1234567890abcdefghij1234567890", category="fact")
    assert store.list_memories() == []


def test_semantic_dedup_and_supersession(store: MemoryStore) -> None:
    first = store.remember("Lives in Austin", category="profile", importance=5)
    assert first["status"] == "stored"

    # Near-duplicate triggers duplicate_candidate
    dup = store.remember("Lives in Austin", category="profile", importance=5)
    assert dup["status"] == "duplicate_candidate"
    assert dup["existing"]["id"] == first["memory"]["id"]

    # Update supersedes cleanly and removes old entry from active retrieval
    updated = store.update(first["memory"]["id"], "Moved to Denver", category="profile")
    assert updated["status"] == "updated"
    assert updated["superseded_id"] == first["memory"]["id"]

    active = store.list_memories(status="active")
    assert [m["content"] for m in active] == ["Moved to Denver"]

    superseded = store.list_memories(status="superseded")
    assert len(superseded) == 1
    assert superseded[0]["superseded_by"] == updated["memory"]["id"]


def test_forget_and_ttl_expiration(store: MemoryStore) -> None:
    past_ms = now_ms() - 10_000
    expired = store.remember(
        "Traveling to Chicago this weekend",
        category="temporary",
        valid_until=past_ms,
    )
    assert expired["status"] == "stored"
    assert store.search("Chicago traveling") == []

    kept = store.remember("Enjoys film photography with Fuji cameras", category="interest")
    assert len(store.search("film photography")) == 1
    store.forget(kept["memory"]["id"])
    assert store.search("film photography") == []


def test_profile_card_export_and_reindex(store: MemoryStore) -> None:
    store.remember("Software engineer using Linux and Hyprland", category="profile", importance=5)
    store.remember("Prefers concise answers without fluff", category="preference", importance=5)
    store.remember("Learning homemade sourdough pizza dough", category="curiosity", importance=3)

    card = store.profile()
    assert "### Profile" in card
    assert "### Preferences" in card
    assert "### Active projects & interests" in card
    assert "Hyprland" in card

    md = store.export_markdown()
    assert "# Personal Memory Export" in md
    assert "sourdough pizza dough" in md

    reindexed = store.reindex()
    assert reindexed["reindexed"] == 3
    assert len(store.search("pizza recipe")) == 1

