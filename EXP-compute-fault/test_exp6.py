"""Deprecated BF16 EXP6 Stage-0 test (depended on the absent ../EXP4 code)."""

from __future__ import annotations


def run_stage0() -> int:
    raise SystemExit(
        "EXP6 BF16 stage0 is deprecated. Unified FP16 checks: "
        "EXP-memory-fault/tests/run_all.py, EXP-joint-fault/tests/run_all.py, "
        "scripts/check_fp16_parity.py."
    )
