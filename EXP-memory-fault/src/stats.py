"""Summaries required by the snapshot BER model: BER_obs and FP16 field counts."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable
import json

from .fault_record import FaultRecord


def record_row(record: FaultRecord) -> dict[str, Any]:
    return {
        "request_id": record.request_id,
        "realization_id": record.realization_id,
        "ber": record.ber,
        "tinj": record.tinj,
        "t_decode": record.t_decode,
        "rho": record.rho,
        "n_valid_kv_bits": record.n_valid_kv_bits,
        "n_fault": record.n_fault,
        "ber_obs": record.ber_obs,
        "n_tokens_at_tinj": record.n_tokens_at_tinj,
        "flips_sign": int(record.flips_by_bit_class.get("sign", 0)),
        "flips_exponent": int(record.flips_by_bit_class.get("exponent", 0)),
        "flips_fraction": int(record.flips_by_bit_class.get("fraction", 0)),
        "n_physical_faults": record.n_physical_faults,
        "n_q_head_exposures": record.n_q_head_exposures,
        "index_digest": record.index_digest,
    }


def summarize_records(records: Iterable[FaultRecord]) -> dict[str, Any]:
    rows = [record_row(r) for r in records]
    if not rows:
        return {"n": 0}
    n_fault = sum(r["n_fault"] for r in rows)
    n_valid = sum(r["n_valid_kv_bits"] for r in rows)
    sign = sum(r["flips_sign"] for r in rows)
    exp = sum(r["flips_exponent"] for r in rows)
    frac = sum(r["flips_fraction"] for r in rows)
    tinj_hist = Counter(r["tinj"] for r in rows)
    return {
        "n": len(rows),
        "mean_ber_obs": (float(n_fault) / float(n_valid)) if n_valid else 0.0,
        "total_faults": n_fault,
        "total_valid_bits": n_valid,
        "flips_sign": sign,
        "flips_exponent": exp,
        "flips_fraction": frac,
        "tinj_histogram": {str(k): int(v) for k, v in sorted(tinj_hist.items())},
    }


def load_eval_rows(raw_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(raw_dir.glob("eval-*.jsonl")) + sorted(raw_dir.glob("results-*.jsonl")):
        if "fault_records" in path.name:
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def attach_clean_baseline(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean = {}
    for r in rows:
        if float(r.get("ber", 1.0)) == 0.0 and str(r.get("scheme", "unprotected")) in {
            "unprotected",
            "clean",
        }:
            clean[(r["benchmark"], r["sample_id"])] = r
    out = []
    for r in rows:
        item = dict(r)
        base = clean.get((r.get("benchmark"), r.get("sample_id")))
        if base is not None:
            item["clean_prediction"] = base.get("prediction", "")
            item["clean_correct"] = bool(base.get("correct", False))
            item["prediction_changed"] = (
                float(r.get("ber", 0.0)) != 0.0
                and (not bool(r.get("numerical_failure", False)))
                and str(r.get("prediction", "")) != str(base.get("prediction", ""))
            )
            item["harmful_sdc"] = (
                float(r.get("ber", 0.0)) != 0.0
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


def accuracy_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if "correct" not in r:
            continue
        key = (
            str(r.get("benchmark", "")),
            float(r.get("ber", 0.0)),
            str(r.get("scheme", "")),
            int(r.get("realization_id", 0)),
        )
        groups[key].append(r)
    table = []
    for (bench, ber, scheme, rid), part in sorted(groups.items()):
        n = len(part)
        n_ok = sum(1 for x in part if bool(x.get("correct")))
        n_fail = sum(1 for x in part if bool(x.get("numerical_failure")))
        n_sdc = sum(1 for x in part if bool(x.get("harmful_sdc")))
        n_chg = sum(1 for x in part if bool(x.get("prediction_changed")))
        acc = (n_ok / n) if n else 0.0
        table.append(
            {
                "benchmark": bench,
                "ber": ber,
                "scheme": scheme,
                "realization_id": rid,
                "n": n,
                "accuracy": acc,
                "numerical_failure_rate": (n_fail / n) if n else 0.0,
                "harmful_sdc_rate": (n_sdc / n) if n else 0.0,
                "prediction_changed_rate": (n_chg / n) if n else 0.0,
            }
        )
    return table
