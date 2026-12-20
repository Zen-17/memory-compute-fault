"""Paper figure for the unified FP16 decode-compute experiment (qK+pV both).

Single-panel remaining-accuracy / drop bars (Clean + configured BER_C values),
completeness-checked against the shared canonical manifest.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

COMPUTE_ROOT = Path(__file__).resolve().parent
JOINT_ROOT = COMPUTE_ROOT.parent / "EXP-joint-fault"
MEM_ROOT = COMPUTE_ROOT.parent / "EXP-memory-fault"
REPO_ROOT = COMPUTE_ROOT.parent
for _p in (JOINT_ROOT, MEM_ROOT, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from joint import INJECTOR_VERSION  # noqa: E402
from joint.stats import grid_config  # noqa: E402
from src.runmeta import (  # noqa: E402
    load_config_file,
    load_manifest_ids,
    load_raw_eval_rows,
    resolve_path,
    verify_manifest_dir,
    verify_run_manifest,
)
from src.validation import validate_grid_rows  # noqa: E402
from viz import style as vstyle  # noqa: E402

BENCH_ORDER = vstyle.BENCH_ORDER
BENCH_LABEL = vstyle.BENCH_LABEL
BENCH_COLOR = vstyle.BENCH_COLOR


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return p, lo, hi


def _output_root(cfg: dict[str, Any]) -> Path:
    raw = cfg.get("output", {}).get("root")
    if raw:
        return resolve_path(COMPUTE_ROOT, str(raw))
    return COMPUTE_ROOT


def _manifest_dir(cfg: dict[str, Any], root: Path) -> Path:
    raw = cfg.get("data", {}).get("reuse_manifests") or cfg.get("data", {}).get("canonical_manifests")
    if raw:
        return resolve_path(REPO_ROOT / "EXP-joint-fault", str(raw))
    return (root / "manifests").resolve()


def _row_cell(row: dict[str, Any]) -> tuple[str, str, float | None]:
    bench = str(row.get("benchmark", ""))
    bs = float(row.get("ber_s", 0.0))
    bc = float(row.get("ber_c", 0.0))
    path = str(row.get("path") or ("clean" if bs == 0.0 and bc == 0.0 else "both"))
    if bs == 0.0 and bc == 0.0:
        return bench, "clean", None
    return bench, path, bc


def summarize_both(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, float | None], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_row_cell(row)].append(row)

    table: list[dict[str, Any]] = []
    for bench in BENCH_ORDER:
        clean_part = groups.get((bench, "clean", None), [])
        if not clean_part:
            continue
        clean_ok = {(bench, str(r.get("sample_id", ""))): bool(r.get("correct")) for r in clean_part}

        def _stats(part: list[dict[str, Any]], ber: float | None) -> dict[str, Any]:
            by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for r in part:
                by_seed[int(r.get("realization_id", 0))].append(r)
            accs = [
                sum(1 for r in rs if r.get("correct")) / len(rs)
                for rs in by_seed.values()
            ]
            acc_mean = float(np.mean(accs)) if accs else 0.0
            acc_std = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
            n_item = int(round(len(part) / len(by_seed))) if by_seed else 0
            k = sum(1 for r in part if r.get("correct"))
            _, lo, hi = _wilson_ci(k, len(part))
            n_fail = sum(1 for r in part if r.get("numerical_failure"))
            sign = sum(int(r.get("compute_flips_sign") or 0) for r in part)
            exp = sum(int(r.get("compute_flips_exponent") or 0) for r in part)
            frac = sum(int(r.get("compute_flips_fraction") or 0) for r in part)
            ret_vals: list[float] = []
            for rs in by_seed.values():
                cc = sum(
                    1 for r in rs if clean_ok.get((bench, str(r.get("sample_id", ""))))
                )
                rr = sum(
                    1
                    for r in rs
                    if clean_ok.get((bench, str(r.get("sample_id", "")))) and r.get("correct")
                )
                if cc > 0:
                    ret_vals.append(rr / cc)
            retention = float(np.mean(ret_vals)) if ret_vals else 0.0
            return {
                "benchmark": bench,
                "path": "clean" if ber is None else "both",
                "target_ber": ber,
                "n": n_item,
                "n_seeds": len(by_seed),
                "correct": k,
                "accuracy": acc_mean,
                "acc_pct": 100.0 * acc_mean,
                "accuracy_std": acc_std,
                "ci95_lo": 100.0 * lo,
                "ci95_hi": 100.0 * hi,
                "acc_drop": 0.0,
                "retention": retention,
                "numerical_failure_rate": (n_fail / len(part)) if part else 0.0,
                "mean_qk_fault_bits": sum(float(r.get("qk_fault_bits") or 0) for r in part) / len(part) if part else 0.0,
                "mean_pv_fault_bits": sum(float(r.get("pv_fault_bits") or 0) for r in part) / len(part) if part else 0.0,
                "compute_flips_sign": sign,
                "compute_flips_exponent": exp,
                "compute_flips_fraction": frac,
            }

        clean_row = _stats(clean_part, None)
        clean_row["retention"] = 1.0 if clean_part else 0.0
        table.append(clean_row)
        bers = sorted(
            {k[2] for k in groups if k[0] == bench and k[1] == "both" and k[2] is not None}
        )
        for ber in bers:
            part = groups.get((bench, "both", float(ber)), [])
            row = _stats(part, float(ber))
            row["acc_drop"] = float(clean_row["accuracy"]) - float(row["accuracy"])
            table.append(row)
    return table


def write_summary(table: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary_fp16.csv"
    md_path = out_dir / "summary_fp16.md"
    keys = list(table[0].keys()) if table else []
    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(table)
    lines = [
        "# Decode compute BER (qK+pV), IEEE FP16",
        "",
        "Prefill and KV storage stay clean. Transient XOR on decode S=QK^T and O=PV.",
        "`n` = items per benchmark per realization; `n_seeds` = realizations; "
        "accuracy = mean over realizations; numerical failures counted as incorrect.",
        "",
        "| Benchmark | BER_C | n | seeds | acc (%) | s.d. | drop | fail (%) | qK bits | pV bits |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        ber = "clean" if row["target_ber"] is None else f"{float(row['target_ber']):.0e}"
        lines.append(
            f"| {BENCH_LABEL.get(row['benchmark'], row['benchmark'])} | {ber} | {row['n']} | "
            f"{row['n_seeds']} | {row['acc_pct']:.1f} | {100.0 * float(row['accuracy_std']):.1f} | "
            f"{float(row['acc_drop']):.3f} | {100.0 * float(row['numerical_failure_rate']):.1f} | "
            f"{float(row['mean_qk_fault_bits']):.1f} | {float(row['mean_pv_fault_bits']):.1f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def _lookup(table: list[dict[str, Any]], bench: str, ber: float | None) -> dict[str, Any]:
    for row in table:
        if row["benchmark"] != bench:
            continue
        if ber is None and row["target_ber"] is None:
            return row
        if ber is not None and row["target_ber"] is not None and abs(float(row["target_ber"]) - float(ber)) < 1e-18:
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


def plot_both(table: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    vstyle.apply_style()
    benches = [b for b in BENCH_ORDER if any(r["benchmark"] == b for r in table)]
    bers = sorted({float(r["target_ber"]) for r in table if r["target_ber"] is not None})
    n_b = len(benches)
    width = 0.24
    x_groups = np.arange(1 + len(bers), dtype=float)
    clean = {bench: float(_lookup(table, bench, None)["accuracy"]) for bench in benches}
    n_item = int(_lookup(table, benches[0], None)["n"])
    n_seeds = max((int(r["n_seeds"]) for r in table if r["target_ber"] is not None), default=1)

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_axisbelow(True)
    for i, bench in enumerate(benches):
        color = BENCH_COLOR[bench]
        light = vstyle.lighten(color)
        xpos = x_groups + (i - (n_b - 1) / 2.0) * width
        remaining = [100.0 * clean[bench]]
        remain_std = [0.0]
        drop = [0.0]
        for ber in bers:
            row = _lookup(table, bench, ber)
            rem = min(float(row["accuracy"]), clean[bench])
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
    ax.set_xticklabels(["Clean"] + [vstyle.ber_tick(b) for b in bers])
    ax.set_xlim(-0.55, len(bers) + 0.45)
    vstyle.style_accuracy_axis(ax)
    ax.set_xlabel(r"$BER_C$")
    ax.text(
        0.015,
        0.975,
        r"Decode compute bit-flip ($S{=}QK^{T}$, $O{=}PV$)",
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
        Patch(facecolor="#E6E6E6", edgecolor="#666666", hatch="////", label="Drop vs Clean")
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
    )
    fig.text(
        0.5,
        -0.015,
        (
            "Qwen3-8B FP16, qK+pV decode compute bit-flip; prefill and KV storage clean. "
            f"$n$ = {n_item} items per benchmark; mean $\\pm$ s.d. over {n_seeds} realizations at $BER_C>0$. "
            "Bars = remaining accuracy; hatched = drop vs Clean; "
            "dashed/dotted = 4-way (25%) / 5-way (20%) chance. "
            "Numerical failures counted as incorrect."
        ),
        ha="center",
        va="top",
        fontsize=7.9,
        color=vstyle.MUTED,
    )
    return vstyle.save_figure(fig, out_dir, "fig_bench_both")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=COMPUTE_ROOT / "configs" / "run_fp16_both.yaml")
    args = parser.parse_args(argv)

    cfg = load_config_file(args.config)
    root = _output_root(cfg)
    manifest_dir = _manifest_dir(cfg, root)
    manifest_meta = verify_manifest_dir(manifest_dir)
    verify_run_manifest(
        root,
        experiment=str(cfg.get("experiment", "compute_fp16_both")),
        cfg=cfg,
        manifest_meta=manifest_meta,
        injector_version=INJECTOR_VERSION,
    )
    manifest_ids = load_manifest_ids(manifest_dir)
    rows = load_raw_eval_rows(root / "raw")
    if not rows:
        raise FileNotFoundError(f"no eval rows under {root / 'raw'}")
    g = grid_config(cfg)
    validate_grid_rows(
        rows,
        manifest_ids=manifest_ids,
        ber_s_list=g["ber_s_list"],
        ber_c_list=g["ber_c_list"],
        paths=g["paths"],
        seeds=g["seeds"],
    )
    table = summarize_both(rows)
    csv_path, md_path = write_summary(table, root / "aggregated")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    for path in plot_both(table, root / "figures"):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
