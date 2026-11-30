"""Tests for deterministic secret filtering."""

import pytest

from personal_memory.secrets import SecretDetectedError, assert_no_secrets, detect_secret


@pytest.mark.parametrize(
    ("text", "expected_rule"),
    [
        ("my key is sk-proj-abcDEF12345678901234567890", "openai_or_anthropic_key"),
        ("token ghp_1234567890abcdefghij1234567890", "github_token"),
        ("aws AKIAIOSFODNN7EXAMPLE here", "aws_access_key"),
        ("-----BEGIN OPENSSH PRIVATE KEY-----", "private_key_pem"),
        ("postgres://alice:supersecretpass@db.example.com/app", "credentialed_url"),
        ("Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123def456", "jwt"),
        ("api_key = super_secret_value_1234567890", "assigned_secret"),
    ],
)
def test_detects_secrets(text: str, expected_rule: str) -> None:
    assert detect_secret(text) == expected_rule
    with pytest.raises(SecretDetectedError):
        assert_no_secrets(text)


@pytest.mark.parametrize(
    "text",
    [
        "Prefers light-roast Ethiopian pour-over coffee.",
        "Curious about local-first SQLite vector search and Hyprland workflows.",
        "Working on a C++20 project using CMake and Qt Quick.",
        "Lives in the Central time zone and likes cooking Italian food.",
    ],
)
def test_allows_normal_memories(text: str) -> None:
    assert detect_secret(text) is None
    assert_no_secrets(text)
