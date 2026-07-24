"""Stable, process-independent random seeds for frozen donor designs."""

from __future__ import annotations

import hashlib
from typing import Any


def stable_uint32(*parts: Any) -> int:
    """Return the established SHA256-derived 32-bit project seed."""
    raw = "|".join(map(str, parts)).encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)
