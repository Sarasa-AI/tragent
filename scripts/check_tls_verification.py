#!/usr/bin/env python3
"""Fail when executable project code disables TLS certificate verification."""

from __future__ import annotations

import io
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = (
    ROOT / "engine",
    ROOT / "data",
    ROOT / "scripts",
    # The 15m track is isolated from the 4h engine, but it downloads over HTTPS,
    # so it is in scope for this scan like any other network-touching code.
    ROOT / "architectures_15m",
)
FORBIDDEN = (
    re.compile(r"\bssl_verify\s*=\s*False\b"),
    re.compile(r"\bverify\s*=\s*False\b"),
    re.compile(r"\bverify_ssl\s*=\s*False\b"),
    re.compile(r"\bssl\s*=\s*False\b"),
)


def executable_text(source: str) -> str:
    """Return token text excluding comments and string literals."""
    kept: list[str] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in {tokenize.COMMENT, tokenize.STRING, tokenize.ENCODING}:
            kept.append(token.string)
    return " ".join(kept)


def find_offenders() -> list[str]:
    offenders: list[str] = []
    for root in SCAN_ROOTS:
        for path in root.rglob("*.py"):
            try:
                code = executable_text(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, tokenize.TokenError) as exc:
                offenders.append(f"{path.relative_to(ROOT)}: unable to scan: {exc}")
                continue
            for pattern in FORBIDDEN:
                if pattern.search(code):
                    offenders.append(f"{path.relative_to(ROOT)}: {pattern.pattern}")
    return offenders


def main() -> int:
    offenders = find_offenders()
    if offenders:
        print("TLS verification bypass detected:", file=sys.stderr)
        print("\n".join(f"  {item}" for item in offenders), file=sys.stderr)
        return 1
    print("TLS verification static check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
