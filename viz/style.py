"""Shared plotting style for the unified FP16 memory/compute/joint figures.

Design goals (architecture-venue style):
  * one restrained hierarchy: sans-serif, thin spines, no chart junk;
  * Okabe-Ito colour-blind-safe benchmark colours, also separable in grayscale;
  * hatched drop segments (works in black & white);
  * one save helper producing vector PDF + 300 dpi PNG.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

BENCH_ORDER = ("commonsense_qa", "hellaswag", "mmlu")
BENCH_LABEL = {
    "commonsense_qa": "CommonsenseQA",
    "hellaswag": "HellaSwag",
    "mmlu": "MMLU",
}

# Okabe-Ito palette (colour-blind safe).  Grayscale luminances are distinct:
# blue (dark) < bluish green (mid) < orange (light).
BENCH_COLOR = {
    "commonsense_qa": "#0072B2",
    "hellaswag": "#E69F00",
    "mmlu": "#009E73",
}

INK = "#1F1F1F"
MUTED = "#555555"
GRID = "#DEDEDE"
CHANCE = "#7A7A7A"
REDUNDANT_DROP_FACTOR = 0.62


def apply_style() -> None:
    """Apply the shared rcParams.  Import matplotlib lazily."""
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.8,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.8,
            "axes.linewidth": 0.7,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.45,
            "hatch.linewidth": 0.65,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
            "legend.frameon": False,
            "legend.handlelength": 1.25,
            "legend.handletextpad": 0.45,
            "legend.columnspacing": 1.35,
        }
    )


def lighten(color: str, factor: float = REDUNDANT_DROP_FACTOR) -> tuple[float, float, float]:
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(color)
    return (r + (1.0 - r) * factor, g + (1.0 - g) * factor, b + (1.0 - b) * factor)


def ber_tick(ber: float) -> str:
    if float(ber) == 0.0:
        return "Clean"
    return rf"$10^{{{int(round(math.log10(float(ber))))}}}$"


def add_chance_lines(ax) -> None:
    """4-way (25%) dashed and 5-way (20%) dotted chance references."""
    ax.axhline(25.0, color=CHANCE, linestyle=(0, (4.0, 2.4)), linewidth=0.8, zorder=1)
    ax.axhline(20.0, color=CHANCE, linestyle=(0, (1.2, 1.8)), linewidth=0.9, zorder=1)


def style_accuracy_axis(ax, *, ylabel: bool = True) -> None:
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.45)
    ax.set_ylim(0.0, 100.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    if ylabel:
        ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel(r"BER")


def save_figure(fig, out_dir: Path, stem: str, *, pad_inches: float = 0.05) -> list[Path]:
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{stem}.pdf"
    png = out_dir / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    return [pdf, png]


def contrast_text_color(rgba: Iterable[float]) -> str:
    r, g, b = list(rgba)[:3]
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#111111" if luminance >= 0.52 else "#FFFFFF"
