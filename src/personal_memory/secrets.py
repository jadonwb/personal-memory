"""Deterministic secret detection before text is embedded or stored."""

from __future__ import annotations

import re

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_fine_grained_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{20,}=*", re.IGNORECASE)),
    ("credentialed_url", re.compile(r"\b[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@[^\s]+", re.IGNORECASE)),
    (
        "assigned_secret",
        re.compile(
            r"\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|secret[_-]?key|password|passwd|private[_-]?key)\s*[:=]\s*['\"]?[A-Za-z0-9/+=_.-]{16,}['\"]?",
            re.IGNORECASE,
        ),
    ),
)


class SecretDetectedError(ValueError):
    """Raised when candidate memory text appears to contain a secret."""

    def __init__(self, rule_name: str) -> None:
        self.rule_name = rule_name
        super().__init__(
            f"Refused to store memory: matched secret filter '{rule_name}'. "
            "Remove credentials, keys, or tokens before saving."
        )


def detect_secret(text: str) -> str | None:
    """Return the matched rule name if text looks like a secret, else None."""
    if not text:
        return None
    for name, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            return name
    return None


def assert_no_secrets(*texts: str) -> None:
    """Raise SecretDetectedError if any provided string matches a secret pattern."""
    for text in texts:
        rule = detect_secret(text)
        if rule is not None:
            raise SecretDetectedError(rule)
