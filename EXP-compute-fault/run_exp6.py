# SPDX-License-Identifier: Apache-2.0
"""EXP6: Decode qK+pV simultaneous compute BER (decade grid).

Prefill and KV storage stay clean. Wraps EXP4's bench runner with path=both.

    python experiments/EXP6/run_exp6.py --stage0
    python experiments/EXP6/run_exp6.py --resume
    python experiments/EXP6/run_exp6.py --aggregate-only
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

EXP6_DIR = Path(__file__).resolve().parent
EXP4_DIR = EXP6_DIR.parent / "EXP4"
REPO_ROOT = EXP6_DIR.parents[1]
for p in (EXP6_DIR, EXP4_DIR, REPO_ROOT):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

DEFAULT_OUT = EXP6_DIR / "results_bench"
DEFAULT_BERS = ("1e-8", "1e-7", "1e-6", "1e-5")
BENCH_ORDER = ("CommonsenseQA", "HellaSwag", "MMLU")
EXP4_COT_SUMMARY = EXP4_DIR / "results_bench_cot" / "summary_bench.csv"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054
              ) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return 100.0 * p, 100.0 * lo, 100.0 * hi


def _ber_key(v) -> float | None:
    if v is None or v == "":
        return None
    return float(v)


def _load_exp4_acc_pct(path: Path) -> dict[tuple, float]:
    """(benchmark, path, ber|None) -> acc_pct from EXP4 CoT summary."""
    cells: dict[tuple, float] = {}
    if not path.is_file():
        return cells
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ber = _ber_key(row.get("target_ber"))
            cells[(row["benchmark"], row["path"], ber)] = float(row["acc_pct"])
    return cells


def _mean(xs: list[float]) -> float:
    return (sum(xs) / len(xs)) if xs else 0.0


def write_exp6_summary(trials: list[dict], out_dir: Path,
                       exp4_csv: Path = EXP4_COT_SUMMARY) -> Path:
    """Accuracy / drop / retention, plus I vs EXP4 qK-only and pV-only."""
    exp4 = _load_exp4_acc_pct(exp4_csv)
    clean: dict[tuple[str, str], bool] = {}
    groups: dict[tuple[str, float | None], list[dict]] = defaultdict(list)
    for t in trials:
        bench, qid = t["benchmark"], t["question_id"]
        path = t.get("path")
        ber = _ber_key(t.get("target_ber"))
        if path == "clean" or ber is None:
            clean[(bench, qid)] = bool(t.get("correct"))
            groups[(bench, None)].append(t)
        elif path == "both":
            groups[(bench, ber)].append(t)

    rows = []
    for bench in BENCH_ORDER:
        clean_ts = groups.get((bench, None), [])
        if not clean_ts:
            continue
        n_clean = len(clean_ts)
        k_clean = sum(1 for r in clean_ts if r.get("correct"))
        acc_c, _lo_c, _hi_c = wilson_ci(k_clean, n_clean)
        n_cc = k_clean
        acc_c4 = exp4.get((bench, "clean", None))
        bers = sorted(b for (bch, b) in groups if bch == bench and b is not None)
        for ber in [None, *bers]:
            ts = groups[(bench, ber)]
            n = len(ts)
            k = sum(1 for r in ts if r.get("correct"))
            unp = sum(1 for r in ts if r.get("pred") is None)
            acc, lo, hi = wilson_ci(k, n)
            retained = 0
            for r in ts:
                if clean.get((bench, r["question_id"])) and r.get("correct"):
                    retained += 1
            ret = (retained / n_cc) if n_cc else 0.0
            drop = (acc_c - acc) / 100.0 if ber is not None else 0.0
            drop_qk = drop_pv = interaction = ""
            if ber is not None and acc_c4 is not None:
                acc_qk = exp4.get((bench, "qK", ber))
                acc_pv = exp4.get((bench, "pV", ber))
                if acc_qk is not None and acc_pv is not None:
                    d_qk = (acc_c4 - acc_qk) / 100.0
                    d_pv = (acc_c4 - acc_pv) / 100.0
                    drop_qk, drop_pv = d_qk, d_pv
                    interaction = drop - d_qk - d_pv
            qk_flips = [float(r.get("qk_fault_bits") or 0) for r in ts]
            pv_flips = [float(r.get("pv_fault_bits") or 0) for r in ts]
            rows.append({
                "benchmark": bench,
                "path": "clean" if ber is None else "both",
                "target_ber": ber,
                "n": n,
                "correct": k,
                "unparsed": unp,
                "accuracy": acc / 100.0,
                "acc_pct": acc,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "acc_drop": drop,
                "n_clean_correct": n_cc,
                "n_retained": retained if ber is not None else n_cc,
                "retention": ret if ber is not None else 1.0,
                "drop_qk_exp4": drop_qk,
                "drop_pv_exp4": drop_pv,
                "interaction_I": interaction,
                "mean_qk_fault_bits": _mean(qk_flips),
                "mean_pv_fault_bits": _mean(pv_flips),
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary_6.csv"
    md_path = out_dir / "summary_6.md"
    fields = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    lines = [
        "# EXP6 qK+pV simultaneous compute-BER",
        "",
        "Decode-only. Prefill and KV storage clean. "
        r"$BER_C$ applied to both $S=QK^{T}$ and $O=PV$.",
        "",
        r"$I = D_{\mathrm{both}} - D_{\mathrm{qK}} - D_{\mathrm{pV}}$ "
        "using EXP4 CoT single-path drops. "
        r"$I>0$ super-additive; $I\approx 0$ additive; $I<0$ sub-additive.",
        "",
        "| Benchmark | path | BER | n | acc (%) | drop | "
        "D_qK | D_pV | I | retention | unparsed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ber = "clean" if r["target_ber"] is None else f"{r['target_ber']:.0e}"

        def _fmt(x) -> str:
            return "" if x == "" else f"{float(x):.3f}"

        lines.append(
            f"| {r['benchmark']} | {r['path']} | {ber} | {r['n']} | "
            f"{r['acc_pct']:.1f} | {r['acc_drop']:.3f} | "
            f"{_fmt(r['drop_qk_exp4'])} | {_fmt(r['drop_pv_exp4'])} | "
            f"{_fmt(r['interaction_I'])} | {r['retention']:.3f} | "
            f"{r['unparsed']} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {csv_path}", flush=True)
    print(f"wrote {md_path}", flush=True)
    return csv_path


def _forward_argv(argv: list[str]) -> list[str]:
    forwarded = [argv[0]]
    i = 1
    while i < len(argv):
        if argv[i] == "--stage0":
            i += 1
            continue
        forwarded.append(argv[i])
        i += 1
    if "--paths" not in forwarded:
        forwarded.extend(["--paths", "both"])
    if "--bers" not in forwarded:
        forwarded.extend(["--bers", *DEFAULT_BERS])
    if "--out-dir" not in forwarded:
        forwarded.extend(["--out-dir", str(DEFAULT_OUT)])
    if "--scheme" not in forwarded:
        forwarded.extend(["--scheme", "cot"])
    if "--n-per-bench" not in forwarded:
        forwarded.extend(["--n-per-bench", "50"])
    if "--skip-plot" not in forwarded:
        forwarded.append("--skip-plot")
    return forwarded


def _post_process(out_dir: Path) -> None:
    from run_exp4_bench import load_existing_trials, trials_path_for

    trials, _ = load_existing_trials(trials_path_for(out_dir))
    if not trials:
        return
    write_exp6_summary(trials, out_dir)
    summary = out_dir / "summary_bench.csv"
    if not summary.is_file():
        return
    try:
        from plot_exp6 import plot_from_summary
        plot_from_summary(summary, out_dir / "figures")
    except Exception as exc:
        print(f"EXP6 plot skipped: {exc}", flush=True)


def main() -> None:
    if "--stage0" in sys.argv:
        from test_exp6 import run_stage0
        raise SystemExit(run_stage0())

    sys.argv = _forward_argv(sys.argv)
    from run_exp4_bench import parse_args, main as bench_main

    bench_main()
    args = parse_args()
    _post_process(args.out_dir)


if __name__ == "__main__":
    main()
