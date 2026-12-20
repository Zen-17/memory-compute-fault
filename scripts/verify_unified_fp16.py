#!/usr/bin/env python3
"""Verify the unified FP16 run (canonical manifest + 3 experiments).

Checks, in order:
  1. canonical manifest hashes / unique ids / 100 items per benchmark;
  2. each experiment's run_manifest signature matches its frozen config + manifest;
  3. raw eval rows cover the full expected cell x seed x sample grid exactly once;
  4. cross-experiment parity on the same (benchmark, sample, realization):
       joint(S=x, C=0)   == memory(S=x)
       joint(S=0, C=y)   == compute(both, C=y)
       clean rows agree across the three experiments.

Run on the server after all evals and plotting finish:

    python scripts/verify_unified_fp16.py --tag 20261217_result
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MEM_ROOT = ROOT / "EXP-memory-fault"
JOINT_ROOT = ROOT / "EXP-joint-fault"
for _p in (MEM_ROOT, JOINT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src import INJECTOR_VERSION as MEM_INJECTOR_VERSION  # noqa: E402
from src.runmeta import (  # noqa: E402
    atomic_write_json,
    load_config_file,
    load_manifest_ids,
    load_raw_eval_rows,
    resolve_path,
    verify_manifest_dir,
    verify_run_manifest,
)
from src.validation import validate_grid_rows, validate_memory_rows  # noqa: E402
from joint import INJECTOR_VERSION as JOINT_INJECTOR_VERSION  # noqa: E402

CFG_MEMORY = ROOT / "EXP-memory-fault" / "configs" / "run_fp16.yaml"
CFG_COMPUTE = ROOT / "EXP-compute-fault" / "configs" / "run_fp16_both.yaml"
CFG_JOINT = ROOT / "EXP-joint-fault" / "configs" / "run_fp16.yaml"

COMPARE_FIELDS = ("prediction", "correct", "numerical_failure")


def _grid_params(cfg: dict[str, Any]) -> dict[str, Any]:
    fm = cfg.get("fault_model", {})
    return {
        "ber_s_list": [float(x) for x in fm.get("ber_storage", [0.0])],
        "ber_c_list": [float(x) for x in fm.get("ber_compute", [0.0])],
        "paths": [str(p) for p in (fm.get("compute_paths") or ["both"])] or ["both"],
        "seeds": [int(x) for x in fm.get("realizations_ids", [1])],
    }


def _sig(row: dict[str, Any]) -> tuple:
    return tuple(row.get(k) for k in COMPARE_FIELDS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="20261217_result")
    args = parser.parse_args(argv)
    os.environ["RUN_TAG"] = str(args.tag)

    cfg_mem = load_config_file(CFG_MEMORY)
    cfg_cmp = load_config_file(CFG_COMPUTE)
    cfg_jnt = load_config_file(CFG_JOINT)

    base_mem = ROOT / "EXP-memory-fault"
    base_cmp = ROOT / "EXP-joint-fault"  # joint.experiment resolves compute cfg from EXP-joint-fault
    base_jnt = ROOT / "EXP-joint-fault"

    root_mem = resolve_path(base_mem, cfg_mem["output"]["root"])
    root_cmp = resolve_path(base_cmp, cfg_cmp["output"]["root"])
    root_jnt = resolve_path(base_jnt, cfg_jnt["output"]["root"])
    manifest_dir = resolve_path(base_mem, cfg_mem["data"]["reuse_manifests"])

    meta = verify_manifest_dir(manifest_dir)
    n_per = int(cfg_mem.get("data", {}).get("n_per_bench", 100))
    counts = {k: int(v) for k, v in meta.get("counts", {}).items()}
    if set(counts) != {"commonsense_qa", "hellaswag", "mmlu"} or any(v != n_per for v in counts.values()):
        raise SystemExit(f"manifest counts invalid: {counts} (expected {n_per} per benchmark)")
    ids = load_manifest_ids(manifest_dir)

    for label, root, cfg, inj, base in (
        ("memory", root_mem, cfg_mem, MEM_INJECTOR_VERSION, base_mem),
        ("compute", root_cmp, cfg_cmp, JOINT_INJECTOR_VERSION, base_cmp),
        ("joint", root_jnt, cfg_jnt, JOINT_INJECTOR_VERSION, base_jnt),
    ):
        if resolve_path(base, cfg["data"]["reuse_manifests"]).resolve() != manifest_dir.resolve():
            raise SystemExit(f"{label}: reuse_manifests does not point to canonical manifest")
        verify_run_manifest(
            root,
            experiment=str(cfg.get("experiment", "")),
            cfg=cfg,
            manifest_meta=meta,
            injector_version=inj,
        )

    rows_mem = load_raw_eval_rows(root_mem / "raw")
    rows_cmp = load_raw_eval_rows(root_cmp / "raw")
    rows_jnt = load_raw_eval_rows(root_jnt / "raw")

    validate_memory_rows(
        rows_mem,
        manifest_ids=ids,
        bers=[float(x) for x in cfg_mem["fault_model"]["ber"]],
        seeds=[int(x) for x in cfg_mem["fault_model"]["realizations_ids"]],
        scheme="unprotected",
    )
    g_cmp = _grid_params(cfg_cmp)
    validate_grid_rows(
        rows_cmp,
        manifest_ids=ids,
        ber_s_list=g_cmp["ber_s_list"],
        ber_c_list=g_cmp["ber_c_list"],
        paths=g_cmp["paths"],
        seeds=g_cmp["seeds"],
    )
    g_jnt = _grid_params(cfg_jnt)
    validate_grid_rows(
        rows_jnt,
        manifest_ids=ids,
        ber_s_list=g_jnt["ber_s_list"],
        ber_c_list=g_jnt["ber_c_list"],
        paths=g_jnt["paths"],
        seeds=g_jnt["seeds"],
    )

    # ----- cross-experiment parity on identical (benchmark, sample, realization)
    mem_idx = {
        (str(r["benchmark"]), str(r["sample_id"]), int(r["realization_id"]), float(r["ber"])): r
        for r in rows_mem
        if str(r.get("scheme", "")) == "unprotected"
    }
    cmp_idx = {
        (str(r["benchmark"]), str(r["sample_id"]), int(r["realization_id"]), float(r["ber_c"])): r
        for r in rows_cmp
        if not (float(r.get("ber_s", 0.0)) == 0.0 and float(r.get("ber_c", 0.0)) == 0.0)
    }
    jnt_idx = {
        (str(r["benchmark"]), str(r["sample_id"]), int(r["realization_id"]), float(r["ber_s"]), float(r["ber_c"])): r
        for r in rows_jnt
    }
    cmp_clean_idx = {
        (str(r["benchmark"]), str(r["sample_id"]), int(r["realization_id"])): r
        for r in rows_cmp
        if float(r.get("ber_s", 0.0)) == 0.0 and float(r.get("ber_c", 0.0)) == 0.0
    }

    mismatches: list[str] = []
    checked = 0
    seeds_mem = [int(x) for x in cfg_mem["fault_model"]["realizations_ids"]]
    # Only compare cells that exist in both experiments: memory/compute grids
    # reach 1e-5, the joint 3x3 grid stops at 1e-6.
    jnt_bs = {float(x) for x in g_jnt["ber_s_list"]}
    jnt_bc = {float(x) for x in g_jnt["ber_c_list"]}
    bers_mem = [
        float(x)
        for x in cfg_mem["fault_model"]["ber"]
        if float(x) > 0.0 and float(x) in jnt_bs
    ]
    bers_cmp = [
        float(x)
        for x in g_cmp["ber_c_list"]
        if float(x) > 0.0 and float(x) in jnt_bc
    ]
    for bench, sample_ids in ids.items():
        for sid in sample_ids:
            for rid in seeds_mem:
                # storage-only joint == memory
                for ber in bers_mem:
                    j = jnt_idx.get((bench, sid, rid, ber, 0.0))
                    m = mem_idx.get((bench, sid, rid, ber))
                    if j is None or m is None:
                        mismatches.append(f"missing storage-only pair {bench}/{sid}/rid{rid}/S={ber}")
                        continue
                    checked += 1
                    if _sig(j) != _sig(m):
                        if len(mismatches) < 12:
                            mismatches.append(
                                f"storage-only mismatch {bench}/{sid}/rid{rid}/S={ber}: "
                                f"memory={_sig(m)} joint={_sig(j)}"
                            )
                # compute-only joint == compute
                for ber_c in bers_cmp:
                    j = jnt_idx.get((bench, sid, rid, 0.0, float(ber_c)))
                    c = cmp_idx.get((bench, sid, rid, float(ber_c)))
                    if j is None or c is None:
                        mismatches.append(f"missing compute-only pair {bench}/{sid}/rid{rid}/C={ber_c}")
                        continue
                    checked += 1
                    if _sig(j) != _sig(c):
                        if len(mismatches) < 12:
                            mismatches.append(
                                f"compute-only mismatch {bench}/{sid}/rid{rid}/C={ber_c}: "
                                f"compute={_sig(c)} joint={_sig(j)}"
                            )
    # clean agreement across the three experiments (rid=0)
    for bench, sample_ids in ids.items():
        for sid in sample_ids:
            c_m = mem_idx.get((bench, sid, 0, 0.0))
            c_c = cmp_clean_idx.get((bench, sid, 0))
            j = jnt_idx.get((bench, sid, 0, 0.0, 0.0))
            if c_m is None or c_c is None or j is None:
                mismatches.append(f"missing clean row {bench}/{sid}/rid0")
            elif not (_sig(c_m) == _sig(c_c) == _sig(j)):
                if len(mismatches) < 12:
                    mismatches.append(
                        f"clean mismatch {bench}/{sid}/rid0: "
                        f"memory={_sig(c_m)} compute={_sig(c_c)} joint={_sig(j)}"
                    )
            else:
                checked += 1

    if mismatches:
        print("CROSS-EXPERIMENT PARITY FAILED:")
        for line in mismatches[:20]:
            print("  -", line)
        print(f"total mismatch/notes: {len(mismatches)}")
        return 1

    top_manifest = {
        "schema": 1,
        "run_tag": str(args.tag),
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "manifest": meta,
        "experiments": {
            "memory": {"root": str(root_mem), "config": str(CFG_MEMORY)},
            "compute": {"root": str(root_cmp), "config": str(CFG_COMPUTE)},
            "joint": {"root": str(root_jnt), "config": str(CFG_JOINT)},
        },
        "row_counts": {
            "memory": len(rows_mem),
            "compute": len(rows_cmp),
            "joint": len(rows_jnt),
            "total": len(rows_mem) + len(rows_cmp) + len(rows_jnt),
        },
        "parity_checks": checked,
    }
    top_path = root_mem.parent / "run_manifest.json"
    atomic_write_json(top_path, top_manifest)
    print("VERIFY PASS")
    print(f"  manifest: {manifest_dir} counts={counts}")
    print(f"  rows: memory={len(rows_mem)} compute={len(rows_cmp)} joint={len(rows_jnt)} total={top_manifest['row_counts']['total']}")
    print(f"  cross-experiment parity checks: {checked} (mismatches: 0)")
    print(f"  wrote {top_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
