"""Paper figures for the unprotected snapshot-BER impact experiment.

Only the unprotected path is plotted. ABFT / repair rows are ignored.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .experiment import PACKAGE_ROOT, load_yaml, resolve_output_root
from .stats import accuracy_summary, attach_clean_baseline, load_eval_rows

BENCH_ORDER = ("commonsense_qa", "hellaswag", "mmlu")
BENCH_LABEL = {
    "commonsense_qa": "CommonsenseQA",
    "hellaswag": "HellaSwag",
    "mmlu": "MMLU",
}
BENCH_COLOR = {
    "commonsense_qa": "#2B6FA3",
    "hellaswag": "#E39B1A",
    "mmlu": "#2E8F4A",
}


def _apply_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 9.5,
            "axes.linewidth": 0.8,
            "figure.dpi": 140,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _lighten(color: str, factor: float = 0.72) -> tuple[float, float, float]:
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(color)
    return (r + (1.0 - r) * factor, g + (1.0 - g) * factor, b + (1.0 - b) * factor)


def _ber_label(ber: float) -> str:
    if float(ber) == 0.0:
        return "Clean"
    exp = int(round(np.log10(float(ber))))
    return rf"$10^{{{exp}}}$"


def _dedup_unprotected(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        if str(row.get("scheme", "")) != "unprotected":
            continue
        key = (
            str(row.get("benchmark", "")),
            str(row.get("sample_id", "")),
            float(row.get("ber", 0.0)),
            int(row.get("realization_id", 0)),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def summarize_unprotected(raw_dir: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows = attach_clean_baseline(_dedup_unprotected(load_eval_rows(raw_dir)))
    per_seed = accuracy_summary(rows)
    grouped: dict[tuple[str, float], dict[str, list[float]]] = defaultdict(
        lambda: {
            "accuracy": [],
            "numerical_failure_rate": [],
            "harmful_sdc_rate": [],
            "prediction_changed_rate": [],
            "n": [],
        }
    )
    for row in per_seed:
        key = (str(row["benchmark"]), float(row["ber"]))
        for field in (
            "accuracy",
            "numerical_failure_rate",
            "harmful_sdc_rate",
            "prediction_changed_rate",
        ):
            grouped[key][field].append(float(row[field]))
        grouped[key]["n"].append(int(row["n"]))

    table: list[dict[str, Any]] = []
    n_items: dict[str, int] = {}
    for (bench, ber), part in sorted(grouped.items()):
        acc_m, acc_s = _mean_std(part["accuracy"])
        fail_m, fail_s = _mean_std(part["numerical_failure_rate"])
        sdc_m, sdc_s = _mean_std(part["harmful_sdc_rate"])
        chg_m, chg_s = _mean_std(part["prediction_changed_rate"])
        n = int(round(float(np.mean(part["n"]))))
        n_items[bench] = n
        table.append(
            {
                "benchmark": bench,
                "ber": ber,
                "n": n,
                "n_seeds": len(part["accuracy"]),
                "accuracy_mean": acc_m,
                "accuracy_std": acc_s,
                "numerical_failure_mean": fail_m,
                "numerical_failure_std": fail_s,
                "harmful_sdc_mean": sdc_m,
                "harmful_sdc_std": sdc_s,
                "prediction_changed_mean": chg_m,
                "prediction_changed_std": chg_s,
            }
        )
    return table, n_items


def _lookup(table: list[dict[str, Any]], bench: str, ber: float) -> dict[str, Any]:
    for row in table:
        if row["benchmark"] == bench and abs(float(row["ber"]) - float(ber)) < 1e-18:
            return row
    raise KeyError(f"missing {bench} ber={ber}")


def _errorbar(ax, xpos, y, yerr) -> None:
    y = np.asarray(y, dtype=float)
    yerr = np.asarray(yerr, dtype=float)
    mask = yerr > 1e-8
    if not np.any(mask):
        return
    ax.errorbar(
        np.asarray(xpos, dtype=float)[mask],
        y[mask],
        yerr=yerr[mask],
        fmt="none",
        ecolor="#222222",
        elinewidth=0.7,
        capsize=1.6,
        zorder=4,
    )


def _save(fig, out_dir: Path, name: str) -> list[Path]:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{name}.pdf"
    png = out_dir / f"{name}.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return [pdf, png]


def plot_unprotected_impact(
    table: list[dict[str, Any]],
    n_items: dict[str, int],
    out_dir: Path,
) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    benches = [b for b in BENCH_ORDER if b in n_items]
    bers = sorted({float(r["ber"]) for r in table})
    n_b = len(benches)
    width = 0.22
    x_groups = np.arange(len(bers))
    clean = {
        bench: float(_lookup(table, bench, 0.0)["accuracy_mean"]) for bench in benches
    }

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.85), sharey=False)
    fig.subplots_adjust(wspace=0.22, top=0.80, bottom=0.28)

    ax_acc, ax_fail, ax_sdc = axes
    ax_acc.set_axisbelow(True)
    ax_fail.set_axisbelow(True)
    ax_sdc.set_axisbelow(True)

    for i, bench in enumerate(benches):
        color = BENCH_COLOR[bench]
        light = _lighten(color, 0.70)
        xpos = x_groups + (i - (n_b - 1) / 2.0) * width
        remaining = []
        remain_std = []
        drop = []
        fail = []
        fail_std = []
        sdc = []
        sdc_std = []
        for ber in bers:
            row = _lookup(table, bench, ber)
            rem = min(float(row["accuracy_mean"]), clean[bench])
            remaining.append(100.0 * rem)
            remain_std.append(100.0 * float(row["accuracy_std"]))
            drop.append(100.0 * max(clean[bench] - rem, 0.0))
            fail.append(100.0 * float(row["numerical_failure_mean"]))
            fail_std.append(100.0 * float(row["numerical_failure_std"]))
            sdc.append(100.0 * float(row["harmful_sdc_mean"]))
            sdc_std.append(100.0 * float(row["harmful_sdc_std"]))

        ax_acc.bar(
            xpos,
            remaining,
            width=width * 0.92,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        ax_acc.bar(
            xpos,
            drop,
            width=width * 0.92,
            bottom=remaining,
            color=light,
            edgecolor=color,
            linewidth=0.35,
            hatch="////",
            zorder=2,
        )
        _errorbar(ax_acc, xpos, remaining, remain_std)
        ax_fail.bar(
            xpos,
            fail,
            width=width * 0.92,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        _errorbar(ax_fail, xpos, fail, fail_std)
        ax_sdc.bar(
            xpos,
            sdc,
            width=width * 0.92,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        _errorbar(ax_sdc, xpos, sdc, sdc_std)

    xticklabels = [_ber_label(b) for b in bers]
    for ax in axes:
        ax.set_xticks(x_groups)
        ax.set_xticklabels(xticklabels)
        ax.set_xlim(-0.55, len(bers) - 0.45)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

    ax_acc.axhline(25.0, color="#777777", linestyle="--", linewidth=0.9, zorder=1)
    ax_acc.axhline(20.0, color="#777777", linestyle=":", linewidth=0.9, zorder=1)
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(0.0, 100.0)
    ax_acc.set_yticks([0, 20, 40, 60, 80, 100])
    ax_acc.text(
        0.02,
        0.97,
        r"(a) Accuracy" + "\n" + r"dashed: 4-way (25%)" + "\n" + r"dotted: 5-way (20%)",
        transform=ax_acc.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color="#333333",
        linespacing=1.25,
    )
    ax_acc.set_xlabel(r"$BER$")

    ax_fail.set_ylabel("Rate (%)")
    ax_fail.set_ylim(0.0, 100.0)
    ax_fail.set_yticks([0, 20, 40, 60, 80, 100])
    ax_fail.text(
        0.02,
        0.97,
        "(b) Numerical failure",
        transform=ax_fail.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        color="#333333",
    )
    ax_fail.set_xlabel(r"$BER$")

    ax_sdc.set_ylabel("Rate (%)")
    ymax_sdc = max(12.0, 1.15 * max(100.0 * r["harmful_sdc_mean"] for r in table))
    ax_sdc.set_ylim(0.0, ymax_sdc)
    ax_sdc.text(
        0.02,
        0.97,
        "(c) Harmful SDC",
        transform=ax_sdc.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        color="#333333",
    )
    ax_sdc.set_xlabel(r"$BER$")

    bench_handles = [
        Patch(facecolor=BENCH_COLOR[b], edgecolor="none", label=BENCH_LABEL[b])
        for b in benches
    ]
    meaning_handles = [
        Patch(facecolor="#5A5A5A", edgecolor="none", label="Remaining accuracy"),
        Patch(
            facecolor="#E8E8E8",
            edgecolor="#666666",
            hatch="////",
            label="Drop vs Clean",
        ),
    ]
    fig.legend(
        handles=bench_handles + meaning_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=5,
        frameon=False,
        handlelength=1.35,
        columnspacing=1.35,
        handletextpad=0.45,
    )

    n_csqa = n_items.get("commonsense_qa", 0)
    n_hs = n_items.get("hellaswag", 0)
    n_mmlu = n_items.get("mmlu", 0)
    fig.text(
        0.5,
        0.02,
        (
            "Unprotected persistent snapshot bit-flip on Qwen3-8B FP16 KV cache. "
            f"$n$ = {n_csqa} (CommonsenseQA), {n_hs} (HellaSwag), {n_mmlu} (MMLU). "
            "Mean $\\pm$ s.d. over 5 realizations at $BER>0$. "
            r"Hatched = drop vs Clean. $t_{\mathrm{inj}}$ = first decode step."
        ),
        ha="center",
        va="top",
        fontsize=8.0,
        color="#444444",
    )
    return _save(fig, out_dir, "unprotected_snapshot_ber_impact")


def plot_accuracy_only(
    table: list[dict[str, Any]],
    n_items: dict[str, int],
    out_dir: Path,
) -> list[Path]:
    """Single-panel analogue of the reference accuracy figure."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    benches = [b for b in BENCH_ORDER if b in n_items]
    bers = sorted({float(r["ber"]) for r in table})
    n_b = len(benches)
    width = 0.24
    x_groups = np.arange(len(bers))
    clean = {
        bench: float(_lookup(table, bench, 0.0)["accuracy_mean"]) for bench in benches
    }

    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    ax.set_axisbelow(True)

    for i, bench in enumerate(benches):
        color = BENCH_COLOR[bench]
        light = _lighten(color, 0.70)
        xpos = x_groups + (i - (n_b - 1) / 2.0) * width
        remaining = []
        remain_std = []
        drop = []
        for ber in bers:
            row = _lookup(table, bench, ber)
            rem = min(float(row["accuracy_mean"]), clean[bench])
            remaining.append(100.0 * rem)
            remain_std.append(100.0 * float(row["accuracy_std"]))
            drop.append(100.0 * max(clean[bench] - rem, 0.0))
        ax.bar(
            xpos,
            remaining,
            width=width * 0.92,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        ax.bar(
            xpos,
            drop,
            width=width * 0.92,
            bottom=remaining,
            color=light,
            edgecolor=color,
            linewidth=0.35,
            hatch="////",
            zorder=2,
        )
        _errorbar(ax, xpos, remaining, remain_std)

    ax.axhline(25.0, color="#777777", linestyle="--", linewidth=0.9, zorder=1)
    ax.axhline(20.0, color="#777777", linestyle=":", linewidth=0.9, zorder=1)
    ax.set_xticks(x_groups)
    ax.set_xticklabels([_ber_label(b) for b in bers])
    ax.set_xlim(-0.55, len(bers) - 0.45)
    ax.set_ylim(0.0, 100.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel(r"$BER$")
    ax.text(
        0.02,
        0.97,
        "(a) Persistent snapshot KV bit-flip\ndashed: 4-way (25%)   dotted: 5-way (20%)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color="#333333",
        linespacing=1.25,
    )

    bench_handles = [
        Patch(facecolor=BENCH_COLOR[b], edgecolor="none", label=BENCH_LABEL[b])
        for b in benches
    ]
    meaning_handles = [
        Patch(facecolor="#5A5A5A", edgecolor="none", label="Remaining accuracy"),
        Patch(
            facecolor="#E8E8E8",
            edgecolor="#666666",
            hatch="////",
            label="Drop vs Clean",
        ),
    ]
    fig.legend(
        handles=bench_handles + meaning_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=5,
        frameon=False,
        handlelength=1.35,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    n_csqa = n_items.get("commonsense_qa", 0)
    n_hs = n_items.get("hellaswag", 0)
    n_mmlu = n_items.get("mmlu", 0)
    fig.text(
        0.5,
        -0.04,
        (
            "Unprotected Qwen3-8B FP16. "
            f"$n$ = {n_csqa} / {n_hs} / {n_mmlu}. "
            r"Hatched = drop vs Clean. $t_{\mathrm{inj}}$ = first decode step."
        ),
        ha="center",
        va="top",
        fontsize=8.0,
        color="#444444",
    )
    fig.tight_layout()
    return _save(fig, out_dir, "unprotected_accuracy_drop")


def write_summary_csv(table: list[dict[str, Any]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "unprotected_plot_summary.csv"
    keys = list(table[0].keys()) if table else []
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for row in table:
            f.write(",".join(str(row[k]) for k in keys) + "\n")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PACKAGE_ROOT / "config.yaml")
    args = parser.parse_args(argv)
    _apply_style()
    cfg = load_yaml(args.config)
    root = resolve_output_root(cfg)
    table, n_items = summarize_unprotected(root / "raw")
    if not table:
        raise FileNotFoundError(f"no unprotected eval rows under {root / 'raw'}")
    fig_dir = root / "figures"
    csv_path = write_summary_csv(table, fig_dir)
    paths = []
    paths.extend(plot_unprotected_impact(table, n_items, fig_dir))
    paths.extend(plot_accuracy_only(table, n_items, fig_dir))
    print(f"wrote {csv_path}")
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
