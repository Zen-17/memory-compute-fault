# SPDX-License-Identifier: Apache-2.0
"""EXP6 remaining-vs-drop bars for qK+pV both, plus EXP4 qK/pV overlay."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

EXP6_DIR = Path(__file__).resolve().parent
EXP4_DIR = EXP6_DIR.parent / "EXP4"
if str(EXP4_DIR) not in sys.path:
    sys.path.insert(0, str(EXP4_DIR))

from plot_exp4_bench import (  # noqa: E402
    BENCH_ORDER, COLOR, _ber_tick_label, _panel, _style,
)

DEFAULT_CSV = EXP6_DIR / "results_bench" / "summary_bench.csv"
DEFAULT_OUT = EXP6_DIR / "results_bench" / "figures"
EXP4_COT = EXP4_DIR / "results_bench_cot" / "summary_bench.csv"


def _ber_key(x) -> float | None:
    if x is None or x == "":
        return None
    return float(x)


def load_summary_cells(path: Path) -> dict[tuple, tuple[int, int]]:
    """(benchmark, path, ber|None) -> (correct, n)."""
    cells: dict[tuple, tuple[int, int]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ber = _ber_key(row.get("target_ber"))
            key = (row["benchmark"], row["path"], ber)
            cells[key] = (int(float(row["correct"])), int(float(row["n"])))
    return cells


def _save(fig, out_dir: Path, stem: str, note: str) -> None:
    import matplotlib.pyplot as plt

    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=7.5,
             color="#333333")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.90), w_pad=1.4)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", bbox_inches="tight",
                    pad_inches=0.04)
    plt.close(fig)
    print(f"wrote {out_dir / (stem + '.png')}")


def _bers_for_figure(cells: dict) -> tuple:
    """Drop $10^{-8}$ (≈ Clean); keep decade ticks from $10^{-7}$ up."""
    bers = sorted({k[2] for k in cells if k[2] is not None})
    return tuple(b for b in bers if b >= 9e-8)


def plot_from_summary(csv_path: Path, out_dir: Path,
                      exp4_csv: Path | None = EXP4_COT) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    cells = load_summary_cells(csv_path)
    bers = _bers_for_figure(cells)
    n_item = 0
    for k, (_c, n) in cells.items():
        if k[1] == "clean":
            n_item = n
            break
    x_labels = ["Clean"] + [_ber_tick_label(b) for b in bers]
    note = (
        rf"$n{{=}}{n_item}$ items per benchmark. Hatched = drop vs Clean. "
        r"Dashed / dotted: 4-way (25%) / 5-way (20%) chance."
    )
    bar_width = 0.28
    _style()

    handles = [Patch(facecolor=COLOR[b], edgecolor="white", label=b)
               for b in BENCH_ORDER]
    handles.append(Patch(facecolor="#888888", edgecolor="white",
                         label="Remaining accuracy"))
    handles.append(Patch(facecolor="#888888", edgecolor="#888888", alpha=0.18,
                         hatch="///", label="Drop vs Clean"))

    fig, ax = plt.subplots(1, 1, figsize=(5.6, 3.55))
    _panel(ax, cells, "both", r"qK + pV  (same $BER_C$)", bers, x_labels,
           bar_width=bar_width)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel(r"Compute BER $BER_C$ (per GEMV-output bit)")
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.02), handlelength=1.4,
               columnspacing=1.15, borderaxespad=0.1)
    _save(fig, out_dir, "fig_bench_both", note)

    if exp4_csv is not None and exp4_csv.is_file():
        exp4 = load_summary_cells(exp4_csv)
        fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.65), sharey=True)
        _panel(axes[0], exp4, "qK", r"(a)  qK-only", bers, x_labels,
               bar_width=bar_width)
        _panel(axes[1], exp4, "pV", r"(b)  pV-only", bers, x_labels,
               bar_width=bar_width)
        _panel(axes[2], cells, "both", r"(c)  qK+pV", bers, x_labels,
               bar_width=bar_width)
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].set_xlabel(r"$BER_C$")
        axes[1].set_xlabel(r"$BER_C$")
        axes[2].set_xlabel(r"$BER_C$")
        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False,
                   bbox_to_anchor=(0.5, 1.02), handlelength=1.4,
                   columnspacing=1.15, borderaxespad=0.1)
        _save(fig, out_dir, "fig_bench_qk_pv_both",
              note + r" (a)(b) = EXP4 CoT; (c) = EXP6.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, default=DEFAULT_CSV)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--exp4-summary", type=Path, default=EXP4_COT)
    args = p.parse_args()
    plot_from_summary(args.summary, args.out_dir, args.exp4_summary)


if __name__ == "__main__":
    main()
