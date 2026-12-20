"""Deprecated BF16 EXP6 runner.

The BF16 / vLLM / EXP4-based EXP6 path is retired and was never self-contained
in this repository (it imported an absent ``../EXP4`` directory).

Use the unified FP16 pipeline instead:

    bash scripts/run_unified_fp16.sh               # server-side driver
    python -m joint.experiment eval --config <EXP-compute-fault/configs/run_fp16_both.yaml>
"""

from __future__ import annotations


def main() -> None:
    raise SystemExit(
        "EXP6 BF16 runner is deprecated. Use scripts/run_unified_fp16.sh "
        "(unified FP16: EXP-memory-fault/src + EXP-joint-fault/joint)."
    )


if __name__ == "__main__":
    main()
