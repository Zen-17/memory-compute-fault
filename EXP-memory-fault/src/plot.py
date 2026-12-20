"""Paper figure for the unified FP16 unprotected snapshot-BER experiment.

Only the unprotected path is plotted.  Raw rows are completeness-checked
against the frozen canonical manifest before anything is drawn.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import INJECTOR_VERSION
from .runmeta import (
    load_config_file,
    load_manifest_ids,
    load_raw_eval_rows,
    resolve_path,
    verify_manifest_dir,
    verify_run_manifest,
)
from .stats import accuracy_summary, attach_clean_baseline
from .validation import validate_memory_rows

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from viz import style as vstyle  # noqa: E402

BENCH_ORDER = vstyle.BENCH_ORDER
BENCH_LABEL = vstyle.BENCH_LABEL
BENCH_COLOR = vstyle.BENCH_COLOR


def _output_root(cfg: dict[str, Any]) -> Path:
    raw = cfg.get("output", {}).get("root")
    if raw:
        return resolve_path(PACKAGE_ROOT, raw)
    return PACKAGE_ROOT


def _manifest_dir(cfg: dict[str, Any], root: Path) -> Path:
    raw = cfg.get("data", {}).get("reuse_manifests") or cfg.get("data", {}).get("canonical_manifests")
    if raw:
        return resolve_path(PACKAGE_ROOT, str(raw))
    return (root / "manifests").resolve()


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def summarize_unprotected(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    unprotected = [r for r in rows if str(r.get("scheme", "")) == "unprotected"]
    tagged = attach_clean_baseline(unprotected)
    per_seed = accuracy_summary(tagged)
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
        if str(row.get("scheme", "")) != "unprotected":
            continue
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
    mask = yerr > 1e-9
    if not np.any(mask):
        return
    ax.errorbar(
        np.asarray(xpos, dtype=float)[mask],
        y[mask],
        yerr=yerr[mask],
        fmt="none",
        ecolor=vstyle.INK,
        elinewidth=0.8,
        capsize=2.0,
        capthick=0.8,
        zorder=5,
    )


def write_summary_csv(table: list[dict[str, Any]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "unprotected_plot_summary.csv"
    keys = list(table[0].keys()) if table else []
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(keys) + "\n")
        for row in table:
            f.write(",".join(str(row[k]) for k in keys) + "\n")
    return path


def plot_accuracy_only(
    table: list[dict[str, Any]],
    n_items: dict[str, int],
    out_dir: Path,
) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    vstyle.apply_style()
    benches = [b for b in BENCH_ORDER if b in n_items]
    bers = sorted({float(r["ber"]) for r in table})
    n_b = len(benches)
    width = 0.24
    x_groups = np.arange(len(bers))
    clean = {bench: float(_lookup(table, bench, 0.0)["accuracy_mean"]) for bench in benches}
    n_seeds = max((int(r["n_seeds"]) for r in table if float(r["ber"]) > 0.0), default=1)

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_axisbelow(True)

    for i, bench in enumerate(benches):
        color = BENCH_COLOR[bench]
        light = vstyle.lighten(color)
        xpos = x_groups + (i - (n_b - 1) / 2.0) * width
        remaining: list[float] = []
        remain_std: list[float] = []
        drop: list[float] = []
        for ber in bers:
            row = _lookup(table, bench, ber)
            rem = min(float(row["accuracy_mean"]), clean[bench])
            remaining.append(100.0 * rem)
            remain_std.append(100.0 * float(row["accuracy_std"]))
            drop.append(100.0 * max(clean[bench] - rem, 0.0))
        ax.bar(
            xpos,
            remaining,
            width=width * 0.9,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        ax.bar(
            xpos,
            drop,
            width=width * 0.9,
            bottom=remaining,
            color=light,
            edgecolor=color,
            linewidth=0.45,
            hatch="////",
            zorder=2,
        )
        _errorbar(ax, xpos, remaining, remain_std)

    vstyle.add_chance_lines(ax)
    ax.set_xticks(x_groups)
    ax.set_xticklabels([vstyle.ber_tick(b) for b in bers])
    ax.set_xlim(-0.55, len(bers) - 0.45)
    vstyle.style_accuracy_axis(ax)
    ax.text(
        0.015,
        0.975,
        "Unprotected KV snapshot bit-flip",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.8,
        color=vstyle.MUTED,
    )

    handles = [
        Patch(facecolor=BENCH_COLOR[b], edgecolor="none", label=BENCH_LABEL[b]) for b in benches
    ]
    handles.append(
        Patch(
            facecolor="#E6E6E6",
            edgecolor="#666666",
            hatch="////",
            label="Drop vs Clean",
        )
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
    )

    n_csqa = n_items.get("commonsense_qa", 0)
    n_hs = n_items.get("hellaswag", 0)
    n_mmlu = n_items.get("mmlu", 0)
    fig.text(
        0.5,
        -0.015,
        (
            "Qwen3-8B FP16, persistent KV snapshot bit-flip at first decode step. "
            f"$n$ = {n_csqa} / {n_hs} / {n_mmlu} items. "
            f"Mean $\\pm$ s.d. over {n_seeds} realizations at $BER>0$. "
            "Bars = remaining accuracy; hatched = drop vs Clean; "
            "dashed/dotted = 4-way (25%) / 5-way (20%) chance. "
            "Numerical failures counted as incorrect."
        ),
        ha="center",
        va="top",
        fontsize=7.9,
        color=vstyle.MUTED,
    )
    return vstyle.save_figure(fig, out_dir, "unprotected_accuracy_drop")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PACKAGE_ROOT / "configs" / "run_fp16.yaml")
    args = parser.parse_args(argv)

    cfg = load_config_file(args.config)
    root = _output_root(cfg)
    manifest_dir = _manifest_dir(cfg, root)
    manifest_meta = verify_manifest_dir(manifest_dir)
    verify_run_manifest(
        root,
        experiment=str(cfg.get("experiment", "memory_fault")),
        cfg=cfg,
        manifest_meta=manifest_meta,
        injector_version=INJECTOR_VERSION,
    )
    manifest_ids = load_manifest_ids(manifest_dir)
    rows = load_raw_eval_rows(root / "raw")
    if not rows:
        raise FileNotFoundError(f"no eval rows under {root / 'raw'}")
    validate_memory_rows(
        rows,
        manifest_ids=manifest_ids,
        bers=[float(x) for x in cfg["fault_model"]["ber"]],
        seeds=[int(x) for x in cfg["fault_model"]["realizations_ids"]],
        scheme="unprotected",
    )
    table, n_items = summarize_unprotected(rows)
    if not table:
        raise ValueError("no unprotected summary rows")
    fig_dir = root / "figures"
    csv_path = write_summary_csv(table, fig_dir)
    paths = plot_accuracy_only(table, n_items, fig_dir)
    print(f"wrote {csv_path}")
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
