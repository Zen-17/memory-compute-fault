"""Three-panel remaining-vs-drop bars for FP16 qK / pV / both compute BER."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

COMPUTE_ROOT = Path(__file__).resolve().parent
JOINT_ROOT = COMPUTE_ROOT.parent / "EXP-joint-fault"
MEM_ROOT = COMPUTE_ROOT.parent / "EXP-memory-fault"

import sys

for p in (JOINT_ROOT, MEM_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from joint.experiment import load_yaml, resolve_output_root  # noqa: E402
from joint.stats import BENCH_LABEL, BENCH_ORDER, load_eval_rows, wilson_ci  # noqa: E402

BENCH_COLOR = {
    "commonsense_qa": "#2B6FA3",
    "hellaswag": "#E39B1A",
    "mmlu": "#2E8F4A",
}
PATH_ORDER = ("qK", "pV", "both")
PATH_TITLE = {
    "qK": r"(a)  qK-only",
    "pV": r"(b)  pV-only",
    "both": r"(c)  qK+pV",
}


def _apply_style() -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.linewidth": 0.8,
            "figure.dpi": 140,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _ber_tick(ber: float | None) -> str:
    if ber is None or float(ber) == 0.0:
        return "Clean"
    return rf"$10^{{{int(round(np.log10(float(ber))))}}}$"


def _path_of(row: dict[str, Any]) -> str:
    ber_c = float(row.get("ber_c", 0.0))
    path = str(row.get("path") or "both")
    if ber_c == 0.0 or path == "clean":
        return "clean"
    return path


def summarize_paths(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean_ok: dict[tuple[str, str], bool] = {}
    groups: dict[tuple[str, str, float | None], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        bench = str(row.get("benchmark", ""))
        qid = str(row.get("sample_id", ""))
        path = _path_of(row)
        ber_c = float(row.get("ber_c", 0.0))
        if path == "clean":
            clean_ok[(bench, qid)] = bool(row.get("correct"))
            groups[(bench, "clean", None)].append(row)
        else:
            groups[(bench, path, ber_c)].append(row)

    table: list[dict[str, Any]] = []
    for bench in BENCH_ORDER:
        clean_part = groups.get((bench, "clean", None), [])
        n_clean = len(clean_part)
        k_clean = sum(1 for r in clean_part if r.get("correct"))
        acc_c, _, _ = wilson_ci(k_clean, n_clean)
        for path in ("clean", *PATH_ORDER):
            bers = [None] if path == "clean" else sorted(
                {k[2] for k in groups if k[0] == bench and k[1] == path and k[2] is not None}
            )
            for ber in bers:
                part = groups.get((bench, path, ber), [])
                if not part:
                    continue
                n = len(part)
                k = sum(1 for r in part if r.get("correct"))
                acc, lo, hi = wilson_ci(k, n)
                n_fail = sum(1 for r in part if r.get("numerical_failure"))
                n_cc = k_clean
                n_ret = sum(
                    1
                    for r in part
                    if clean_ok.get((bench, str(r.get("sample_id")))) and r.get("correct")
                )
                sign = sum(int(r.get("compute_flips_sign") or 0) for r in part)
                exp = sum(int(r.get("compute_flips_exponent") or 0) for r in part)
                frac = sum(int(r.get("compute_flips_fraction") or 0) for r in part)
                table.append(
                    {
                        "benchmark": bench,
                        "path": path,
                        "target_ber": ber,
                        "n": n,
                        "correct": k,
                        "accuracy": acc,
                        "acc_pct": 100.0 * acc,
                        "ci95_lo": 100.0 * lo,
                        "ci95_hi": 100.0 * hi,
                        "acc_drop": (acc_c - acc) if ber is not None else 0.0,
                        "retention": (n_ret / n_cc) if n_cc else 0.0,
                        "numerical_failure_rate": (n_fail / n) if n else 0.0,
                        "mean_qk_fault_bits": sum(float(r.get("qk_fault_bits") or 0) for r in part) / n,
                        "mean_pv_fault_bits": sum(float(r.get("pv_fault_bits") or 0) for r in part) / n,
                        "compute_flips_sign": sign,
                        "compute_flips_exponent": exp,
                        "compute_flips_fraction": frac,
                    }
                )
    return table


def write_summary(table: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary_fp16.csv"
    md_path = out_dir / "summary_fp16.md"
    if not table:
        csv_path.write_text("", encoding="utf-8")
        md_path.write_text("# FP16 compute BER\n\nNo rows.\n", encoding="utf-8")
        return csv_path, md_path
    keys = list(table[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(table)
    lines = [
        "# Decode compute BER, IEEE FP16",
        "",
        r"Prefill and KV storage stay clean. Transient XOR on decode $S=QK^{\top}$ (qK)",
        r"and/or $O=PV$ (pV). Encoding is 1 sign + 5 exponent + 10 fraction.",
        "",
        "| Benchmark | path | BER | n | acc (%) | drop | fail | qK bits | pV bits |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        ber = "clean" if row["target_ber"] is None else f"{float(row['target_ber']):.0e}"
        lines.append(
            f"| {BENCH_LABEL.get(row['benchmark'], row['benchmark'])} | {row['path']} | "
            f"{ber} | {row['n']} | {row['acc_pct']:.1f} | {float(row['acc_drop']):.3f} | "
            f"{100.0 * float(row['numerical_failure_rate']):.1f} | "
            f"{float(row['mean_qk_fault_bits']):.1f} | {float(row['mean_pv_fault_bits']):.1f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def _lookup(table: list[dict[str, Any]], bench: str, path: str, ber: float | None) -> dict[str, Any]:
    for row in table:
        if row["benchmark"] != bench or row["path"] != path:
            continue
        if ber is None and row["target_ber"] is None:
            return row
        if ber is not None and row["target_ber"] is not None:
            if abs(float(row["target_ber"]) - float(ber)) < 1e-18:
                return row
    raise KeyError(f"missing {bench} {path} ber={ber}")


def plot_three_paths(table: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    benches = [b for b in BENCH_ORDER if any(r["benchmark"] == b for r in table)]
    bers = sorted({float(r["target_ber"]) for r in table if r["target_ber"] is not None})
    x = np.arange(1 + len(bers), dtype=float)
    width = 0.26
    n_item = 0
    for row in table:
        if row["path"] == "clean":
            n_item = int(row["n"])
            break

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.65), sharey=True)
    fig.subplots_adjust(wspace=0.18, top=0.82, bottom=0.22, left=0.06, right=0.99)
    for ax, path in zip(axes, PATH_ORDER):
        ax.set_axisbelow(True)
        ax.set_title(PATH_TITLE[path], loc="left", fontsize=11)
        n_b = len(benches)
        for i, bench in enumerate(benches):
            color = BENCH_COLOR[bench]
            xpos = x + (i - (n_b - 1) / 2.0) * width
            remaining = []
            drop = []
            clean = float(_lookup(table, bench, "clean", None)["accuracy"])
            remaining.append(100.0 * clean)
            drop.append(0.0)
            for ber in bers:
                row = _lookup(table, bench, path, ber)
                rem = min(float(row["accuracy"]), clean)
                remaining.append(100.0 * rem)
                drop.append(100.0 * max(clean - rem, 0.0))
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
                facecolor=color,
                edgecolor=color,
                linewidth=0.35,
                alpha=0.18,
                hatch="///",
                zorder=2,
            )
        ax.axhline(25.0, color="#777777", linestyle="--", linewidth=0.9, zorder=1)
        ax.axhline(20.0, color="#777777", linestyle=":", linewidth=0.9, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(["Clean"] + [_ber_tick(b) for b in bers])
        ax.set_ylim(0.0, 100.0)
        ax.set_xlabel(r"$BER_C$")
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
    axes[0].set_ylabel("Accuracy (%)")

    handles = [
        Patch(facecolor=BENCH_COLOR[b], edgecolor="white", label=BENCH_LABEL[b])
        for b in benches
    ]
    handles.append(Patch(facecolor="#888888", edgecolor="white", label="Remaining accuracy"))
    handles.append(
        Patch(facecolor="#888888", edgecolor="#888888", alpha=0.18, hatch="///", label="Drop vs Clean")
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
        handlelength=1.4,
        columnspacing=1.15,
        borderaxespad=0.1,
    )
    fig.text(
        0.5,
        0.01,
        rf"$n{{=}}{n_item}$ items per benchmark. IEEE FP16 (1-5-10). "
        r"Hatched = drop vs Clean. Dashed / dotted: 4-way (25%) / 5-way (20%). "
        r"Prefill and KV storage clean.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#333333",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        dest = out_dir / f"fig_bench_qk_pv_both_fp16.{ext}"
        fig.savefig(dest, bbox_inches="tight", pad_inches=0.04, dpi=300 if ext == "png" else None)
        paths.append(dest)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=COMPUTE_ROOT / "config_fp16.yaml")
    args = parser.parse_args(argv)
    _apply_style()
    cfg = load_yaml(args.config)
    root = resolve_output_root(cfg)
    rows = load_eval_rows(root / "raw")
    if not rows:
        raise FileNotFoundError(f"no eval jsonl under {root / 'raw'}")
    table = summarize_paths(rows)
    fig_dir = root / "figures"
    csv_path, md_path = write_summary(table, fig_dir)
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    for path in plot_three_paths(table, fig_dir):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
