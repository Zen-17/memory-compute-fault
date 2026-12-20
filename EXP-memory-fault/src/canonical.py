"""Build / verify the canonical 100-questions-per-benchmark manifest.

All three unified FP16 experiments (memory-only, compute-only, joint) must read
this exact frozen manifest.  Building is idempotent: an existing manifest is
verified (hashes + unique ids + counts) and never silently overwritten.

    python -m src.canonical --config configs/manifest_fp16.yaml
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .datasets import (
    _subsample,
    _with_index,
    build_benchmark,
    save_manifests,
    validate_unique_sample_ids,
)
from .runmeta import (
    atomic_write_json,
    load_config_file,
    resolve_path,
    sha256_file,
    verify_manifest_dir,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BENCH_ORDER = ("commonsense_qa", "hellaswag", "mmlu")


def build_canonical(
    cfg: dict[str, Any],
    *,
    force: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    data = cfg.get("data", {})
    seed = int(cfg.get("manifest_seed", 17))
    n_per = int(data.get("n_per_bench", 100))
    if out_dir is None:
        raw_dir = data.get("canonical_manifests") or data.get("reuse_manifests")
        if not raw_dir:
            raise ValueError("config.data.canonical_manifests is required")
        out_dir = resolve_path(PACKAGE_ROOT, str(raw_dir))
    out_dir = Path(out_dir)

    if not force and (out_dir / "manifest_meta.json").is_file():
        meta = verify_manifest_dir(out_dir)
        print(f"[canonical] existing manifest verified: {out_dir} counts={meta.get('counts')}")
        return meta

    benches = list(cfg.get("benchmarks", {}).keys()) or list(BENCH_ORDER)
    built: dict[str, list] = {}
    pools: dict[str, int] = {}
    for name in benches:
        pool = build_benchmark(name, cfg, smoke=False)
        validate_unique_sample_ids(pool, f"{name} pool")
        pools[name] = len(pool)
        if len(pool) < n_per:
            raise ValueError(f"{name}: pool has {len(pool)} samples < n_per_bench={n_per}")
        chosen = _with_index(_subsample(pool, n_per, seed))
        validate_unique_sample_ids(chosen, name)
        if len(chosen) != n_per:
            raise ValueError(f"{name}: expected {n_per} samples after subsample, got {len(chosen)}")
        built[name] = chosen

    out_dir.mkdir(parents=True, exist_ok=True)
    save_manifests(built, out_dir)

    files: dict[str, dict[str, Any]] = {}
    for name, samples in built.items():
        path = out_dir / f"{name}_samples.jsonl"
        files[name] = {"jsonl": path.name, "sha256": sha256_file(path), "n": len(samples)}

    meta = {
        "schema": 1,
        "kind": "canonical_manifest_fp16_unified",
        "run_tag": str(cfg.get("run_tag", "")),
        "manifest_seed": seed,
        "n_per_bench": n_per,
        "pool_counts": pools,
        "counts": {k: len(v) for k, v in built.items()},
        "files": files,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(out_dir / "manifest_meta.json", meta)
    print(f"[canonical] wrote {out_dir} counts={meta['counts']} pools={pools}")
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PACKAGE_ROOT / "configs" / "manifest_fp16.yaml")
    parser.add_argument("--force", action="store_true", help="rebuild and overwrite manifest_meta.json")
    args = parser.parse_args(argv)
    cfg = load_config_file(args.config)
    build_canonical(cfg, force=bool(args.force))


if __name__ == "__main__":
    main()
