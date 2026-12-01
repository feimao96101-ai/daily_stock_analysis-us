# -*- coding: utf-8 -*-
"""RFC 6238 TOTP (6-digit, 30s step) verification using Python stdlib only.

Used as the out-of-band human confirmation gate for Alpaca live orders so a
local script or agent cannot forge a live approval even if it steals a local
browser session.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import stat
import struct
import time
from pathlib import Path
from typing import Optional

DEFAULT_TOTP_PERIOD = 30
DEFAULT_TOTP_DIGITS = 6
DEFAULT_VALID_WINDOW = 1


def _decode_base32_secret(secret: str) -> bytes:
    cleaned = "".join(str(secret or "").strip().split()).upper()
    if not cleaned:
        raise ValueError("TOTP secret is empty")
    padding = (-len(cleaned)) % 8
    return base64.b32decode(cleaned + ("=" * padding), casefold=True)


def generate_totp(
    secret: str,
    *,
    for_time: Optional[float] = None,
    period: int = DEFAULT_TOTP_PERIOD,
    digits: int = DEFAULT_TOTP_DIGITS,
) -> str:
    """Compute the RFC 6238 TOTP code for the given Base32 secret."""
    key = _decode_base32_secret(secret)
    ts = time.time() if for_time is None else float(for_time)
    counter = int(ts // period)
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    binary = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(binary % (10**digits)).zfill(digits)


def verify_totp(
    secret: str,
    code: Optional[str],
    *,
    for_time: Optional[float] = None,
    period: int = DEFAULT_TOTP_PERIOD,
    digits: int = DEFAULT_TOTP_DIGITS,
    valid_window: int = DEFAULT_VALID_WINDOW,
) -> bool:
    """Verify a 6-digit TOTP code with constant-time comparison."""
    candidate = "".join(str(code or "").strip().split())
    if not candidate.isdigit() or len(candidate) != digits:
        return False
    try:
        _decode_base32_secret(secret)
    except Exception:
        return False

    base_ts = time.time() if for_time is None else float(for_time)
    for step_offset in range(-valid_window, valid_window + 1):
        expected = generate_totp(
            secret,
            for_time=base_ts + step_offset * period,
            period=period,
            digits=digits,
        )
        if hmac.compare_digest(expected, candidate):
            return True
    return False


def load_isolated_live_file() -> tuple[Optional[dict[str, str]], Optional[str]]:
    """Load isolated live credentials/TOTP file if configured.

    Returns ``(data, error_message)``. Enforces POSIX permissions <= 0600 so
    group/other-readable credential files are refused fail-closed.
    """
    raw_path = os.getenv("DSA_ALPACA_LIVE_CREDENTIALS_FILE", "").strip()
    if not raw_path:
        return None, None
    path = Path(raw_path).expanduser()
    if not path.is_file():
        return None, f"Isolated live credentials file not found: {path}"
    try:
        file_mode = stat.S_IMODE(path.stat().st_mode)
    except OSError as exc:
        return None, f"Cannot stat isolated live credentials file: {exc}"
    if file_mode & 0o077:
        return (
            None,
            f"Isolated live credentials file {path} has insecure permissions "
            f"({oct(file_mode)}); run chmod 600.",
        )

    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return None, f"Cannot read isolated live credentials file: {exc}"
    if not text:
        return None, "Isolated live credentials file is empty."

    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON in isolated live credentials file: {exc}"
        if not isinstance(parsed, dict):
            return None, "Isolated live credentials JSON must be an object."
        return {str(k): str(v).strip() for k, v in parsed.items() if v is not None}, None

    data: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        data[k.strip()] = v.strip().strip('"').strip("'")
    return data, None


def resolve_live_totp_secret() -> Optional[str]:
    """Return the configured Base32 TOTP secret for live trading, or None."""
    isolated, err = load_isolated_live_file()
    if err is None and isolated:
        for key in ("totp_secret", "DSA_ALPACA_LIVE_TOTP_SECRET"):
            val = (isolated.get(key) or "").strip()
            if val:
                return val
    env_val = os.getenv("DSA_ALPACA_LIVE_TOTP_SECRET", "").strip()
    return env_val or None
