"""Run the unprotected joint storage + compute BER experiment.

    python -m joint.experiment stage0
    python -m joint.experiment make-manifest
    python -m joint.experiment eval --gpu 0
    python -m joint.experiment aggregate
    python -m joint.experiment plot
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import INJECTOR_VERSION, MEM_ROOT, MODEL_NAME, PACKAGE_ROOT
from .evaluate import score_sample
from .stats import load_eval_rows, summarize_grid, write_summary

LOG = logging.getLogger("joint_fault")


def load_yaml(path: Path) -> dict[str, Any]:
    from src.runmeta import load_config_file

    return load_config_file(path)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def append_jsonl(path: Path, obj: Any) -> None:
    from src.runmeta import append_jsonl as _append_jsonl_safe

    _append_jsonl_safe(path, obj)


def resolve_manifest_dir(cfg: dict[str, Any], root: Path) -> Path:
    raw = cfg.get("data", {}).get("reuse_manifests") or cfg.get("data", {}).get("canonical_manifests")
    if raw:
        from src.runmeta import resolve_path

        return resolve_path(PACKAGE_ROOT, str(raw))
    return (root / "manifests").resolve()


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def resolve_output_root(cfg: dict[str, Any]) -> Path:
    root = cfg.get("output", {}).get("root")
    if root:
        p = Path(root)
        return p if p.is_absolute() else PACKAGE_ROOT / p
    return PACKAGE_ROOT / "artifacts" / "full"


def _with_index(samples):
    from src.prompts import PreparedSample

    out = []
    for i, s in enumerate(samples):
        extra = dict(s.extra or {})
        extra["stable_index"] = i
        out.append(
            PreparedSample(
                benchmark=s.benchmark,
                sample_id=s.sample_id,
                subject=s.subject,
                prompt=s.prompt,
                candidates=list(s.candidates),
                label_index=int(s.label_index),
                random_guess=float(s.random_guess),
                extra=extra,
            )
        )
    return out


def _subsample(samples, n: int, seed: int):
    if n <= 0 or n >= len(samples):
        return samples
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    idx = rng.choice(len(samples), size=int(n), replace=False)
    idx.sort()
    return [samples[int(i)] for i in idx.tolist()]


def shard_samples(samples, gpu_id: int, n_gpus: int):
    if n_gpus <= 1:
        return list(samples)
    out = []
    for i, s in enumerate(samples):
        extra = s.extra or {}
        idx = int(extra.get("stable_index", i))
        if idx % n_gpus == gpu_id:
            out.append(s)
    return out


def completed_keys(raw_dir: Path) -> set[tuple]:
    """Union of completed keys over every eval-*.jsonl shard in raw_dir."""
    from src.runmeta import iter_jsonl

    keys: set[tuple] = set()
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        return keys
    for path in sorted(raw_dir.glob("eval-*.jsonl")):
        for obj in iter_jsonl(path, strict=False):
            try:
                ber_s = float(obj.get("ber_s", 0.0))
                ber_c = float(obj.get("ber_c", 0.0))
                compute_path = str(obj.get("path") or "both")
                if ber_s == 0.0 and ber_c == 0.0:
                    compute_path = "clean"
                keys.add(
                    (
                        str(obj.get("benchmark", "")),
                        str(obj.get("sample_id", "")),
                        ber_s,
                        ber_c,
                        compute_path,
                        int(obj.get("realization_id", 0)),
                    )
                )
            except (TypeError, ValueError):
                continue
    return keys


def iter_cells(cfg: dict[str, Any], args: argparse.Namespace):
    ber_s_list = [
        float(x)
        for x in (
            args.ber_s.split(",")
            if getattr(args, "ber_s", "")
            else cfg["fault_model"]["ber_storage"]
        )
    ]
    ber_c_list = [
        float(x)
        for x in (
            args.ber_c.split(",")
            if getattr(args, "ber_c", "")
            else cfg["fault_model"]["ber_compute"]
        )
    ]
    seeds = [
        int(x)
        for x in (
            args.seeds.split(",")
            if getattr(args, "seeds", "")
            else cfg["fault_model"]["realizations_ids"]
        )
    ]
    if getattr(args, "paths", "") and str(args.paths).strip():
        paths = [p.strip() for p in str(args.paths).split(",") if p.strip()]
    else:
        paths = [str(p) for p in cfg["fault_model"].get("compute_paths", ["both"])]
    if not paths:
        paths = ["both"]
    for ber_s in ber_s_list:
        for ber_c in ber_c_list:
            run_seeds = [0] if ber_s == 0.0 and ber_c == 0.0 else seeds
            if ber_s == 0.0 and ber_c == 0.0:
                cell_paths = ["clean"]
            elif ber_c == 0.0:
                cell_paths = ["both"]
            else:
                cell_paths = paths
            for path in cell_paths:
                for rid in run_seeds:
                    yield float(ber_s), float(ber_c), str(path), int(rid)


def cmd_make_manifest(cfg: dict[str, Any], smoke: bool) -> None:
    from src.datasets import build_benchmark, load_prepared, save_manifests

    root = resolve_output_root(cfg)
    setup_logging(root / "logs" / "manifest.log")
    reuse = cfg.get("data", {}).get("reuse_manifests")
    if reuse and not smoke:
        from src.runmeta import verify_manifest_dir

        canon = resolve_manifest_dir(cfg, root)
        if (canon / "manifest_meta.json").is_file():
            meta = verify_manifest_dir(canon)
            LOG.info("using canonical manifest (read-only): %s counts=%s", canon, meta.get("counts"))
            return
    benches = list(cfg.get("benchmarks", {}).keys()) or ["commonsense_qa", "hellaswag", "mmlu"]
    n_per = int(cfg.get("data", {}).get("n_per_bench", 50))
    if smoke:
        n_per = int(cfg.get("data", {}).get("smoke_n_per_bench", 2))
    reuse_path = resolve_manifest_dir(cfg, root) if reuse else MEM_ROOT / "artifacts" / "full" / "manifests"
    built = {}
    for name in benches:
        samples = None
        if reuse_path.is_dir() and not smoke:
            samples = load_prepared(reuse_path, name)
            if samples:
                LOG.info("reusing %s manifest (%d) from %s", name, len(samples), reuse_path)
        if samples is None:
            LOG.info("building %s (smoke=%s)", name, smoke)
            samples = build_benchmark(name, cfg, smoke=smoke)
        samples = _with_index(_subsample(samples, n_per, int(cfg.get("manifest_seed", 17))))
        built[name] = samples
        LOG.info("  %s: %d samples", name, len(samples))
    save_manifests(built, root / "manifests")
    dump_json(
        root / "manifests" / "manifest_meta.json",
        {
            "smoke": smoke,
            "n_per_bench": n_per,
            "reuse_manifests": str(reuse_path),
            "counts": {k: len(v) for k, v in built.items()},
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def _load_model(cfg: dict[str, Any], device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .compute_hook import install_compute_hook

    model_cfg = cfg["model"]
    name = model_cfg["name_or_path"]
    local_only = bool(model_cfg.get("local_files_only", True))
    kwargs: dict[str, Any] = {
        "torch_dtype": torch.float16,
        "attn_implementation": model_cfg.get("attn_implementation", "eager"),
        "local_files_only": local_only,
    }
    try:
        import accelerate  # noqa: F401

        if device.startswith("cuda"):
            kwargs["device_map"] = {"": device}
    except ImportError:
        pass
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=local_only)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if "device_map" not in kwargs and device.startswith("cuda"):
        model.to(device)
    model.eval()
    install_compute_hook(model)
    return model, tokenizer


def cmd_eval(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    import torch

    from src.coords import qwen3_8b_space
    from src.datasets import build_benchmark, load_prepared
    from src.gqa import qwen3_8b_gqa

    root = resolve_output_root(cfg)
    gpu_id = int(args.gpu)
    device_id = int(args.device) if getattr(args, "device", None) is not None else gpu_id
    n_gpus = int(args.n_gpus) if getattr(args, "n_gpus", None) else int(
        cfg.get("runtime", {}).get("n_gpus") or len(cfg.get("runtime", {}).get("gpus", [0]))
    )
    setup_logging(root / "logs" / f"eval-gpu{gpu_id}.log")
    smoke = bool(args.smoke or cfg.get("stage") == "debug")
    device = f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"

    from src.runmeta import ensure_run_manifest, verify_manifest_dir

    manifest_dir = resolve_manifest_dir(cfg, root)
    manifest_meta = (
        verify_manifest_dir(manifest_dir)
        if (manifest_dir / "manifest_meta.json").is_file()
        else None
    )
    if cfg.get("data", {}).get("reuse_manifests") and manifest_meta is None:
        raise FileNotFoundError(
            f"canonical manifest directory missing/not verified: {manifest_dir}. "
            "Build it first with EXP-memory-fault: python -m src.canonical --config configs/manifest_fp16.yaml"
        )
    ensure_run_manifest(
        root,
        experiment=str(cfg.get("experiment", "joint_fault")),
        cfg=cfg,
        manifest_meta=manifest_meta,
        package_root=PACKAGE_ROOT,
        injector_version=INJECTOR_VERSION,
        extra={"mode": "joint_unprotected_eval", "run_tag": cfg.get("run_tag")},
    )

    model, tokenizer = _load_model(cfg, device)
    space = qwen3_8b_space()
    gqa = qwen3_8b_gqa()
    tinj_mode = str(args.tinj_mode or cfg["fault_model"]["tinj_mode"])
    master_seed = int(cfg.get("master_seed", 17))
    keep_locations = bool(cfg["fault_model"].get("keep_locations", False))
    benches = (
        args.benchmarks.split(",")
        if args.benchmarks
        else list(cfg.get("benchmarks", {}).keys())
    )
    if not benches:
        benches = ["commonsense_qa", "hellaswag", "mmlu"]
    limit = int(args.limit) if getattr(args, "limit", 0) else 0

    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / f"eval-gpu{gpu_id}.jsonl"
    rec_path = raw_dir / f"fault_records-gpu{gpu_id}.jsonl"
    done = completed_keys(raw_dir)
    cells = list(iter_cells(cfg, args))

    for bench in benches:
        samples = load_prepared(manifest_dir, bench)
        if samples is None:
            if cfg.get("data", {}).get("reuse_manifests"):
                raise FileNotFoundError(f"canonical manifest missing for {bench} under {manifest_dir}")
            LOG.info("manifest missing for %s; building", bench)
            samples = build_benchmark(bench, cfg, smoke=smoke)
            samples = _with_index(
                _subsample(
                    samples,
                    int(cfg.get("data", {}).get("n_per_bench", 50)),
                    int(cfg.get("manifest_seed", 17)),
                )
            )
        shard = shard_samples(samples, gpu_id, n_gpus)
        if limit > 0:
            shard = shard[:limit]
        LOG.info("%s shard gpu=%d: %d / %d cells=%d", bench, gpu_id, len(shard), len(samples), len(cells))
        for sample in shard:
            for ber_s, ber_c, path, rid in cells:
                key = (
                    bench,
                    sample.sample_id,
                    float(ber_s),
                    float(ber_c),
                    str(path),
                    int(rid),
                )
                if key in done:
                    continue
                result = score_sample(
                    model,
                    tokenizer,
                    sample,
                    ber_s=float(ber_s),
                    ber_c=float(ber_c),
                    path=str(path),
                    tinj_mode=tinj_mode,
                    realization_id=int(rid),
                    master_seed=master_seed,
                    space=space,
                    gqa=gqa,
                    keep_locations=keep_locations,
                )
                append_jsonl(out, result.row)
                done.add(key)
                if result.record is not None and float(ber_s) > 0.0:
                    payload = result.record.to_json()
                    if len(payload.get("indices", [])) > 10_000:
                        payload["indices"] = []
                        payload["locations"] = []
                    payload["ber_s"] = float(ber_s)
                    payload["ber_c"] = float(ber_c)
                    append_jsonl(rec_path, payload)
                LOG.info(
                    "%s %s S=%g C=%g path=%s F%s pred=%s correct=%s qk=%s pv=%s store=%s",
                    bench,
                    sample.sample_id,
                    ber_s,
                    ber_c,
                    path,
                    rid,
                    result.prediction,
                    result.correct,
                    result.row.get("qk_fault_bits"),
                    result.row.get("pv_fault_bits"),
                    result.row.get("n_storage_fault"),
                )


def cmd_aggregate(cfg: dict[str, Any]) -> None:
    root = resolve_output_root(cfg)
    setup_logging(root / "logs" / "aggregate.log")

    from src.runmeta import load_manifest_ids, verify_manifest_dir, verify_run_manifest

    manifest_dir = resolve_manifest_dir(cfg, root)
    manifest_meta = verify_manifest_dir(manifest_dir)
    verify_run_manifest(
        root,
        experiment=str(cfg.get("experiment", "joint_fault")),
        cfg=cfg,
        manifest_meta=manifest_meta,
        injector_version=INJECTOR_VERSION,
    )
    manifest_ids = load_manifest_ids(manifest_dir)
    rows = load_eval_rows(root / "raw")
    if not rows:
        raise FileNotFoundError(f"no eval jsonl under {root / 'raw'}")
    from .stats import validate_rows_for_config

    validate_rows_for_config(rows, manifest_ids=manifest_ids, cfg=cfg)
    table = summarize_grid(rows)
    dump_json(root / "aggregated" / "summary_joint.json", table)
    csv_path, md_path = write_summary(table, root / "aggregated")
    LOG.info("wrote %s (%d cells)", csv_path, len(table))
    LOG.info("wrote %s", md_path)


def cmd_stage0() -> int:
    if str(PACKAGE_ROOT) not in sys.path:
        sys.path.insert(0, str(PACKAGE_ROOT))
    from tests.test_joint import run_stage0

    return run_stage0()


def main(argv: list[str] | None = None) -> None:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", type=Path, default=PACKAGE_ROOT / "config.yaml")
    parser = argparse.ArgumentParser(
        description="Unprotected joint storage + compute BER experiment",
        parents=[shared],
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage0", parents=[shared])
    p_man = sub.add_parser("make-manifest", parents=[shared])
    p_man.add_argument("--smoke", action="store_true")
    p_eval = sub.add_parser("eval", parents=[shared])
    p_eval.add_argument("--gpu", type=int, default=0)
    p_eval.add_argument("--device", type=int, default=None)
    p_eval.add_argument("--n-gpus", type=int, default=None)
    p_eval.add_argument("--smoke", action="store_true")
    p_eval.add_argument("--benchmarks", type=str, default="")
    p_eval.add_argument("--ber-s", type=str, default="")
    p_eval.add_argument("--ber-c", type=str, default="")
    p_eval.add_argument("--seeds", type=str, default="")
    p_eval.add_argument("--paths", type=str, default="")
    p_eval.add_argument("--tinj-mode", type=str, default="")
    p_eval.add_argument("--limit", type=int, default=0)
    sub.add_parser("aggregate", parents=[shared])
    sub.add_parser("plot", parents=[shared])

    args = parser.parse_args(argv)
    if args.cmd == "stage0":
        raise SystemExit(cmd_stage0())
    cfg = load_yaml(args.config)
    if args.cmd == "make-manifest":
        cmd_make_manifest(cfg, smoke=bool(args.smoke))
    elif args.cmd == "eval":
        cmd_eval(cfg, args)
    elif args.cmd == "aggregate":
        cmd_aggregate(cfg)
    elif args.cmd == "plot":
        from .plot import main as plot_main

        plot_main(["--config", str(args.config)])
    else:
        raise SystemExit(f"unknown command {args.cmd}")


if __name__ == "__main__":
    main()
