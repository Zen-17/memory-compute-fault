"""Accuracy / drop / interaction summaries for the joint BER grid."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

BENCH_ORDER = ("commonsense_qa", "hellaswag", "mmlu")
BENCH_LABEL = {
    "commonsense_qa": "CommonsenseQA",
    "hellaswag": "HellaSwag",
    "mmlu": "MMLU",
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return p, lo, hi


def load_eval_rows(raw_dir: Path) -> list[dict[str, Any]]:
    from src.runmeta import iter_jsonl

    rows: list[dict[str, Any]] = []
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        return rows
    for path in sorted(raw_dir.glob("eval-*.jsonl")):
        rows.extend(iter_jsonl(path, strict=False))
    return rows


def _is_clean(row: dict[str, Any]) -> bool:
    return float(row.get("ber_s", 1.0)) == 0.0 and float(row.get("ber_c", 1.0)) == 0.0


def attach_clean_baseline(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        if _is_clean(r):
            clean[(str(r["benchmark"]), str(r["sample_id"]))] = r
    out = []
    for r in rows:
        item = dict(r)
        base = clean.get((str(r.get("benchmark")), str(r.get("sample_id"))))
        if base is not None:
            item["clean_prediction"] = base.get("prediction", "")
            item["clean_correct"] = bool(base.get("correct", False))
            item["prediction_changed"] = (
                not _is_clean(r)
                and (not bool(r.get("numerical_failure", False)))
                and str(r.get("prediction", "")) != str(base.get("prediction", ""))
            )
            item["harmful_sdc"] = (
                not _is_clean(r)
                and bool(base.get("correct", False))
                and (not bool(r.get("correct", False)))
                and (not bool(r.get("numerical_failure", False)))
            )
        else:
            item.setdefault("clean_prediction", "")
            item.setdefault("clean_correct", False)
            item.setdefault("prediction_changed", False)
            item.setdefault("harmful_sdc", False)
        out.append(item)
    return out


def _mean(xs: list[float]) -> float:
    return (sum(xs) / len(xs)) if xs else 0.0


def grid_config(cfg: dict[str, Any]) -> dict[str, Any]:
    fm = cfg.get("fault_model", {})
    return {
        "ber_s_list": [float(x) for x in fm.get("ber_storage", [0.0])],
        "ber_c_list": [float(x) for x in fm.get("ber_compute", [0.0])],
        "paths": [str(p) for p in (fm.get("compute_paths") or ["both"])] or ["both"],
        "seeds": [int(x) for x in fm.get("realizations_ids", [1])],
    }


def validate_rows_for_config(
    rows: list[dict[str, Any]],
    *,
    manifest_ids: dict[str, list[str]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    from src.validation import validate_grid_rows

    g = grid_config(cfg)
    return validate_grid_rows(
        rows,
        manifest_ids=manifest_ids,
        ber_s_list=g["ber_s_list"],
        ber_c_list=g["ber_c_list"],
        paths=g["paths"],
        seeds=g["seeds"],
    )


def summarize_grid(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tagged = attach_clean_baseline(rows)
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    clean_ok: dict[tuple[str, str], bool] = {}
    for r in tagged:
        if _is_clean(r):
            clean_ok[(str(r["benchmark"]), str(r["sample_id"]))] = bool(r.get("correct"))
        key = (
            str(r.get("benchmark", "")),
            float(r.get("ber_s", 0.0)),
            float(r.get("ber_c", 0.0)),
            int(r.get("realization_id", 0)),
        )
        groups[key].append(r)

    per_seed: list[dict[str, Any]] = []
    for (bench, ber_s, ber_c, rid), part in sorted(groups.items()):
        n = len(part)
        n_ok = sum(1 for x in part if bool(x.get("correct")))
        n_fail = sum(1 for x in part if bool(x.get("numerical_failure")))
        n_sdc = sum(1 for x in part if bool(x.get("harmful_sdc")))
        n_chg = sum(1 for x in part if bool(x.get("prediction_changed")))
        acc, lo, hi = wilson_ci(n_ok, n)
        n_cc = sum(
            1
            for x in part
            if clean_ok.get((bench, str(x.get("sample_id"))))
        )
        n_ret = sum(
            1
            for x in part
            if clean_ok.get((bench, str(x.get("sample_id")))) and bool(x.get("correct"))
        )
        per_seed.append(
            {
                "benchmark": bench,
                "ber_s": ber_s,
                "ber_c": ber_c,
                "realization_id": rid,
                "n": n,
                "correct": n_ok,
                "accuracy": acc,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "numerical_failure_rate": (n_fail / n) if n else 0.0,
                "harmful_sdc_rate": (n_sdc / n) if n else 0.0,
                "prediction_changed_rate": (n_chg / n) if n else 0.0,
                "retention": (n_ret / n_cc) if n_cc else 0.0,
                "mean_qk_fault_bits": _mean([float(x.get("qk_fault_bits") or 0) for x in part]),
                "mean_pv_fault_bits": _mean([float(x.get("pv_fault_bits") or 0) for x in part]),
                "mean_storage_fault": _mean([float(x.get("n_storage_fault") or x.get("n_fault") or 0) for x in part]),
            }
        )

    by_cell: dict[tuple[str, float, float], list[dict[str, Any]]] = defaultdict(list)
    for row in per_seed:
        by_cell[(row["benchmark"], float(row["ber_s"]), float(row["ber_c"]))].append(row)

    clean_acc: dict[str, float] = {}
    for (bench, ber_s, ber_c), part in by_cell.items():
        if ber_s == 0.0 and ber_c == 0.0:
            clean_acc[bench] = _mean([float(x["accuracy"]) for x in part])

    table: list[dict[str, Any]] = []
    unknown = sorted({k[0] for k in by_cell} - set(BENCH_ORDER))
    if unknown:
        raise ValueError(f"unexpected benchmark(s) in eval rows: {unknown}")
    for bench in BENCH_ORDER:
        acc_c = clean_acc.get(bench)
        if acc_c is None and any(k[0] == bench for k in by_cell):
            raise ValueError(f"missing clean cell (BER_S=0, BER_C=0) for benchmark {bench}")
        cells = [(k[1], k[2], v) for k, v in by_cell.items() if k[0] == bench]
        cells.sort()
        drops: dict[tuple[float, float], float] = {}
        for ber_s, ber_c, part in cells:
            acc = _mean([float(x["accuracy"]) for x in part])
            drop = (acc_c - acc) if acc_c is not None else 0.0
            drops[(ber_s, ber_c)] = drop
        for ber_s, ber_c, part in cells:
            acc = _mean([float(x["accuracy"]) for x in part])
            drop = drops[(ber_s, ber_c)]
            if ber_s != 0.0:
                if (ber_s, 0.0) not in drops:
                    raise ValueError(
                        f"missing storage-only marginal cell (BER_S={ber_s}, BER_C=0) for {bench}"
                    )
                d_s = drops[(ber_s, 0.0)]
            else:
                d_s = 0.0
            if ber_c != 0.0:
                if (0.0, ber_c) not in drops:
                    raise ValueError(
                        f"missing compute-only marginal cell (BER_S=0, BER_C={ber_c}) for {bench}"
                    )
                d_c = drops[(0.0, ber_c)]
            else:
                d_c = 0.0
            interaction = ""
            if ber_s != 0.0 and ber_c != 0.0:
                interaction = drop - d_s - d_c
            acc_c_cell = acc_c if acc_c is not None else acc
            table.append(
                {
                    "benchmark": bench,
                    "ber_s": ber_s,
                    "ber_c": ber_c,
                    "n": int(round(_mean([int(x["n"]) for x in part]))),
                    "n_seeds": len(part),
                    "accuracy_mean": acc,
                    "accuracy_std": (
                        0.0
                        if len(part) < 2
                        else (
                            sum((float(x["accuracy"]) - acc) ** 2 for x in part) / (len(part) - 1)
                        )
                        ** 0.5
                    ),
                    "acc_drop": drop,
                    "drop_storage": d_s if ber_s != 0.0 else 0.0,
                    "drop_compute": d_c if ber_c != 0.0 else 0.0,
                    "interaction_I": interaction,
                    "retention_mean": _mean([float(x["retention"]) for x in part]),
                    "numerical_failure_mean": _mean([float(x["numerical_failure_rate"]) for x in part]),
                    "harmful_sdc_mean": _mean([float(x["harmful_sdc_rate"]) for x in part]),
                    "prediction_changed_mean": _mean(
                        [float(x["prediction_changed_rate"]) for x in part]
                    ),
                    "mean_qk_fault_bits": _mean([float(x["mean_qk_fault_bits"]) for x in part]),
                    "mean_pv_fault_bits": _mean([float(x["mean_pv_fault_bits"]) for x in part]),
                    "mean_storage_fault": _mean([float(x["mean_storage_fault"]) for x in part]),
                    "clean_accuracy": acc_c_cell,
                    "ci95_lo": _mean([float(x["ci95_lo"]) for x in part]),
                    "ci95_hi": _mean([float(x["ci95_hi"]) for x in part]),
                }
            )
    return table


def write_summary(table: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary_joint.csv"
    md_path = out_dir / "summary_joint.md"
    if not table:
        csv_path.write_text("", encoding="utf-8")
        md_path.write_text("# Joint storage + compute BER\n\nNo rows.\n", encoding="utf-8")
        return csv_path, md_path
    keys = list(table[0].keys())
    with csv_path.open("w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for row in table:
            f.write(",".join(str(row[k]) for k in keys) + "\n")
    lines = [
        "# Joint storage + compute BER (unprotected)",
        "",
        r"Storage: one-shot persistent FP16 XOR on KV at $t_{\mathrm{inj}}$.",
        r"Compute: transient FP16 XOR on decode $S=QK^{\top}$ and $O=PV$.",
        r"$I = D_{\mathrm{joint}} - D_S - D_C$. $I\approx 0$ additive; $I>0$ super-additive; $I<0$ overlap/floor.",
        "",
        "| Benchmark | BER_S | BER_C | n | acc | drop | D_S | D_C | I | fail | SDC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt_ber(x: float) -> str:
        if float(x) == 0.0:
            return "0"
        return f"{float(x):.0e}"

    def _fmt_i(x) -> str:
        if x == "" or x is None:
            return ""
        return f"{float(x):.3f}"

    for row in table:
        lines.append(
            f"| {BENCH_LABEL.get(row['benchmark'], row['benchmark'])} | "
            f"{_fmt_ber(row['ber_s'])} | {_fmt_ber(row['ber_c'])} | {row['n']} | "
            f"{100.0 * float(row['accuracy_mean']):.1f} | {float(row['acc_drop']):.3f} | "
            f"{float(row['drop_storage']):.3f} | {float(row['drop_compute']):.3f} | "
            f"{_fmt_i(row['interaction_I'])} | {100.0 * float(row['numerical_failure_mean']):.1f} | "
            f"{100.0 * float(row['harmful_sdc_mean']):.1f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path
