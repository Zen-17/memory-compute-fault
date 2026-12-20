"""Deprecated BF16 EXP6 plotting script.

Use the unified FP16 script instead (single-panel qK+pV figure):

    python EXP-compute-fault/plot_fp16.py --config EXP-compute-fault/configs/run_fp16_both.yaml
"""

from __future__ import annotations


def main() -> None:
    raise SystemExit(
        "EXP6 BF16 plotter is deprecated. Use EXP-compute-fault/plot_fp16.py "
        "with configs/run_fp16_both.yaml (FP16)."
    )


if __name__ == "__main__":
    main()
