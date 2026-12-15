"""Decode-time joint storage + compute BER, unprotected impact only."""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MEM_ROOT = PACKAGE_ROOT.parent / "EXP-memory-fault"
if str(MEM_ROOT) not in sys.path:
    sys.path.append(str(MEM_ROOT))

INJECTOR_VERSION = "joint_storage_compute_v1"
MODEL_NAME = "unprotected_snapshot_plus_decode_compute_bit_flip"
