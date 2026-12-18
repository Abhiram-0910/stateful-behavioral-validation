"""Deliberate faults in a saved slot file, recorded byte by byte."""

import hashlib
from pathlib import Path
from typing import Any

from sbv.errors import ProbeError


def corrupt(path: Path, offset: int, xor: int) -> dict[str, Any]:
    """XOR the byte at `offset` with `xor`, in place. A negative offset counts from the end,
    because the payload's position depends on how many tokens were saved."""
    data = bytearray(path.read_bytes())
    position = offset + len(data) if offset < 0 else offset
    if not 0 <= position < len(data):
        raise ProbeError(f"offset {offset} is outside {path.name}, which has {len(data)} bytes")
    before = hashlib.sha256(data).hexdigest()
    old = data[position]
    data[position] ^= xor
    path.write_bytes(data)
    return {
        "event": "corrupt",
        "filename": path.name,
        "changes": [{"offset": position, "old": old, "new": data[position]}],
        "sha256_before": before,
        "sha256_after": hashlib.sha256(data).hexdigest(),
    }
