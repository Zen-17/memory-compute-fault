"""Stable RNG. Never use Python's salted built-in hash()."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def stable_u64(*parts: Any) -> int:
    h = hashlib.sha256()
    h.update(b"kv-snapshot-ber-v1")
    for part in parts:
        h.update(b"\x1f")
        h.update(str(part).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "little")


def make_generator(*parts: Any) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(stable_u64(*parts)))


def digest_int64(values: np.ndarray) -> str:
    arr = np.sort(np.asarray(values, dtype=np.int64).reshape(-1))
    return hashlib.sha256(arr.tobytes()).hexdigest()
