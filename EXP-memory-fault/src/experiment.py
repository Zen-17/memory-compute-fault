"""Run the snapshot storage-error experiment.

Paired schemes in one trial share Request + t_inj + Fault Locations + Bit Positions.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import INJECTOR_VERSION, MODEL_NAME
from .cache_ops import get_seq_length
from .coords import KVBitSpace, qwen3_8b_space
from .gqa import qwen3_8b_gqa
from .session import open_session
from .stats import accuracy_summary, attach_clean_baseline, load_eval_rows, record_row, summarize_records
from .synthetic import append_clean_token, make_cache

LOG = logging.getLogger("kv_snapshot")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> dict[str, Any]:
    from .runmeta import load_config_file

    return load_config_file(path)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def append_jsonl(path: Path, obj: Any) -> None:
    from .runmeta import append_jsonl as _append_jsonl_safe

    _append_jsonl_safe(path, obj)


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
    return PACKAGE_ROOT


def result_payload(result, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row = {
        "request_id": result.request_id,
        "scheme": result.scheme,
        "prompt_tokens": result.prompt_tokens,
        "generated_ids": result.generated_ids,
        "numerical_failure": result.numerical_failure,
        "detected": result.detected,
        "repaired": result.repaired,
        "tinj": result.tinj,
        "rho": result.rho,
        "checksum_ok_before_inject": result.checksum_ok_before_inject,
        "checksum_ok_after_inject": result.checksum_ok_after_inject,
        "failure_type": result.failure_type,
        "steps_injected": result.steps_injected,
    }
    if result.record is not None:
        row.update(record_row(result.record))
    if extra:
        row.update(extra)
    return row


def cmd_synthetic(cfg: dict[str, Any]) -> None:
    """Exercise the PDF timeline on a toy KV cache (no model weights)."""
    root = resolve_output_root(cfg)
    setup_logging(root / "logs" / "synthetic.log")
    space = KVBitSpace(
        n_layers=int(cfg.get("synthetic", {}).get("n_layers", 2)),
        n_kv_heads=int(cfg.get("synthetic", {}).get("n_kv_heads", 2)),
        head_dim=int(cfg.get("synthetic", {}).get("head_dim", 4)),
    )
    gqa = qwen3_8b_gqa()
    t_decode = int(cfg["decode"]["t_decode"])
    n_prompt = int(cfg.get("synthetic", {}).get("n_prompt_tokens", 8))
    bers = [float(x) for x in cfg["fault_model"]["ber"]]
    n_real = int(cfg["fault_model"]["realizations"])
    tinj_mode = str(cfg["fault_model"]["tinj_mode"])
    master_seed = int(cfg.get("master_seed", 17))
    n_req = int(cfg.get("synthetic", {}).get("n_requests", 4))

    records = []
    out = root / "raw" / "synthetic_results.jsonl"
    if out.exists():
        out.unlink()
    for req in range(n_req):
        request_id = f"syn-{req}"
        for ber in bers:
            n_rep = 1 if ber == 0.0 else n_real
            for r in range(n_rep):
                session_u = open_session(
                    space=space,
                    request_id=request_id,
                    realization_id=r,
                    ber=ber,
                    t_decode=t_decode,
                    tinj_mode=tinj_mode,
                    scheme="unprotected",
                    master_seed=master_seed,
                    gqa=gqa,
                )
                cache = make_cache(space, n_prompt, seed=req)
                session_u.on_prefill(cache)
                for t in range(1, t_decode + 1):
                    session_u.maybe_inject(t, cache)
                    cache = append_clean_token(cache, space, seed=1000 * req + t)
                    session_u.after_write(cache)
                rec = session_u.fault_record
                if rec is not None:
                    records.append(rec)

                session_a = open_session(
                    space=space,
                    request_id=request_id,
                    realization_id=r,
                    ber=ber,
                    t_decode=t_decode,
                    tinj_mode=tinj_mode,
                    scheme="abft",
                    master_seed=master_seed,
                    gqa=gqa,
                    fault_record=rec,
                )
                cache_a = make_cache(space, n_prompt, seed=req)
                session_a.on_prefill(cache_a)
                for t in range(1, t_decode + 1):
                    session_a.maybe_inject(t, cache_a)
                    cache_a = append_clean_token(cache_a, space, seed=1000 * req + t)
                    session_a.after_write(cache_a)

                append_jsonl(
                    out,
                    {
                        "request_id": request_id,
                        "ber": ber,
                        "realization_id": r,
                        "tinj": session_u.injection_time.tinj,
                        "rho": session_u.injection_time.rho,
                        "unprotected_detected": bool(session_u.event.detected) if session_u.event else False,
                        "unprotected_repaired": bool(session_u.event.repaired) if session_u.event else False,
                        "abft_detected": bool(session_a.event.detected) if session_a.event else False,
                        "abft_repaired": bool(session_a.event.repaired) if session_a.event else False,
                        "same_tinj": session_u.injection_time.tinj == session_a.injection_time.tinj,
                        "same_digest": (
                            rec is not None
                            and session_a.fault_record is not None
                            and rec.index_digest == session_a.fault_record.index_digest
                        ),
                        "seq_unprotected": get_seq_length(cache),
                        "seq_abft": get_seq_length(cache_a),
                        "fault": record_row(rec) if rec is not None else {},
                    },
                )
    summary = summarize_records(records)
    dump_json(root / "aggregated" / "synthetic_summary.json", summary)
    LOG.info("synthetic summary %s", summary)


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


def resolve_manifest_dir(cfg: dict[str, Any], root: Path) -> Path:
    """Directory holding the frozen canonical manifest used by this run."""
    raw = cfg.get("data", {}).get("reuse_manifests") or cfg.get("data", {}).get("canonical_manifests")
    if raw:
        from .runmeta import resolve_path

        return resolve_path(PACKAGE_ROOT, str(raw))
    return (root / "manifests").resolve()


def completed_eval_keys(raw_dir: Path) -> set[tuple[str, str, float, int, str]]:
    """Union of completed keys over every shard file in raw_dir (GPU-count agnostic)."""
    from .runmeta import iter_jsonl

    keys: set[tuple[str, str, float, int, str]] = set()
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        return keys
    for path in sorted(raw_dir.glob("eval-*.jsonl")):
        for obj in iter_jsonl(path, strict=False):
            try:
                keys.add(
                    (
                        str(obj.get("benchmark", "")),
                        str(obj.get("sample_id", "")),
                        float(obj.get("ber", 0.0)),
                        int(obj.get("realization_id", 0)),
                        str(obj.get("scheme", "")),
                    )
                )
            except (TypeError, ValueError):
                continue
    return keys


def cmd_make_manifest(cfg: dict[str, Any], smoke: bool) -> None:
    from .datasets import build_benchmark, save_manifests

    root = resolve_output_root(cfg)
    setup_logging(root / "logs" / "manifest.log")
    reuse = cfg.get("data", {}).get("reuse_manifests")
    if reuse and not smoke:
        from .runmeta import verify_manifest_dir

        canon = resolve_manifest_dir(cfg, root)
        if (canon / "manifest_meta.json").is_file():
            meta = verify_manifest_dir(canon)
            LOG.info("using canonical manifest (read-only): %s counts=%s", canon, meta.get("counts"))
            return
    benches = list(cfg.get("benchmarks", {}).keys()) or ["commonsense_qa", "hellaswag", "mmlu"]
    built = {}
    for name in benches:
        LOG.info("Building manifest for %s (smoke=%s)", name, smoke)
        built[name] = build_benchmark(name, cfg, smoke=smoke)
        LOG.info("  %s: %d samples", name, len(built[name]))
    save_manifests(built, root / "manifests")
    dump_json(
        root / "manifests" / "manifest_meta.json",
        {
            "smoke": smoke,
            "counts": {k: len(v) for k, v in built.items()},
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def cmd_eval(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    import torch

    from .datasets import build_benchmark, load_prepared
    from .evaluate import score_paired_schemes

    root = resolve_output_root(cfg)
    gpu_id = int(args.gpu)
    device_id = int(args.device) if getattr(args, "device", None) is not None else gpu_id
    n_gpus = int(args.n_gpus) if getattr(args, "n_gpus", None) else int(
        cfg.get("runtime", {}).get("n_gpus")
        or len(cfg.get("runtime", {}).get("gpus", [0]))
    )
    setup_logging(root / "logs" / f"eval-gpu{gpu_id}.log")
    smoke = bool(args.smoke or cfg.get("stage") == "debug")

    from .runmeta import ensure_run_manifest, verify_manifest_dir

    manifest_dir = resolve_manifest_dir(cfg, root)
    manifest_meta = (
        verify_manifest_dir(manifest_dir)
        if (manifest_dir / "manifest_meta.json").is_file()
        else None
    )
    if cfg.get("data", {}).get("reuse_manifests") and manifest_meta is None:
        raise FileNotFoundError(
            f"canonical manifest directory missing/not verified: {manifest_dir}. "
            "Run `python -m src.canonical --config configs/manifest_fp16.yaml` first."
        )
    ensure_run_manifest(
        root,
        experiment=str(cfg.get("experiment", "memory_fault")),
        cfg=cfg,
        manifest_meta=manifest_meta,
        package_root=PACKAGE_ROOT,
        injector_version=INJECTOR_VERSION,
        extra={"mode": "benchmark_eval", "run_tag": cfg.get("run_tag")},
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_cfg = cfg["model"]
    name = model_cfg["name_or_path"]
    local_only = bool(model_cfg.get("local_files_only", True))
    device = f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"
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

    from .coords import qwen3_8b_space
    from .gqa import qwen3_8b_gqa

    space = qwen3_8b_space()
    gqa = qwen3_8b_gqa()
    tinj_mode = str(args.tinj_mode or cfg["fault_model"]["tinj_mode"])
    bers = [float(x) for x in (args.bers.split(",") if args.bers else cfg["fault_model"]["ber"])]
    seeds = [int(x) for x in (args.seeds.split(",") if args.seeds else cfg["fault_model"]["realizations_ids"])]
    schemes = (
        [s.strip() for s in str(args.schemes).split(",") if s.strip()]
        if str(getattr(args, "schemes", "") or "").strip()
        else list(cfg.get("schemes", ["unprotected", "abft"]))
    )
    master_seed = int(cfg.get("master_seed", 17))
    keep_locations = bool(cfg["fault_model"].get("keep_locations", False))
    benches = args.benchmarks.split(",") if args.benchmarks else list(cfg.get("benchmarks", {}).keys())
    if not benches:
        benches = ["commonsense_qa", "hellaswag", "mmlu"]

    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / f"eval-gpu{gpu_id}.jsonl"
    rec_path = raw_dir / f"fault_records-gpu{gpu_id}.jsonl"
    done = completed_eval_keys(raw_dir)

    for bench in benches:
        samples = load_prepared(manifest_dir, bench)
        if samples is None:
            if cfg.get("data", {}).get("reuse_manifests"):
                raise FileNotFoundError(f"canonical manifest missing for {bench} under {manifest_dir}")
            LOG.info("manifest missing for %s; building", bench)
            samples = build_benchmark(bench, cfg, smoke=smoke)
        shard = shard_samples(samples, gpu_id, n_gpus)
        LOG.info("%s shard gpu=%d: %d / %d", bench, gpu_id, len(shard), len(samples))
        for sample in shard:
            for ber in bers:
                run_seeds = [0] if ber == 0.0 else seeds
                for rid in run_seeds:
                    already = [
                        (bench, sample.sample_id, float(ber), int(rid), s) in done
                        for s in schemes
                    ]
                    if all(already):
                        continue
                    pair = score_paired_schemes(
                        model,
                        tokenizer,
                        sample,
                        schemes=schemes,
                        ber=float(ber),
                        tinj_mode=tinj_mode,
                        realization_id=int(rid),
                        master_seed=master_seed,
                        space=space,
                        gqa=gqa,
                        keep_locations=keep_locations,
                    )
                    for scheme, result in pair.items():
                        append_jsonl(out, result.row)
                        done.add((bench, sample.sample_id, float(ber), int(rid), scheme))
                        if result.record is not None and scheme == "unprotected":
                            payload = result.record.to_json()
                            if len(payload.get("indices", [])) > 10_000:
                                payload["indices"] = []
                                payload["locations"] = []
                            append_jsonl(rec_path, payload)
                    LOG.info(
                        "%s %s ber=%g F%s pred=%s correct=%s",
                        bench,
                        sample.sample_id,
                        ber,
                        rid,
                        pair.get("unprotected", pair[next(iter(pair))]).prediction,
                        pair.get("unprotected", pair[next(iter(pair))]).correct,
                    )


def cmd_run(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    import torch

    from .pipeline import paired_schemes, run_request

    root = resolve_output_root(cfg)
    setup_logging(root / "logs" / f"gpu{int(args.gpu)}.log")
    model_cfg = cfg["model"]
    device_id = int(args.device) if args.device is not None else int(args.gpu)
    device = f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"

    from transformers import AutoModelForCausalLM, AutoTokenizer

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

    space = qwen3_8b_space()
    gqa = qwen3_8b_gqa()
    t_decode = int(cfg["decode"]["t_decode"])
    tinj_mode = str(args.tinj_mode or cfg["fault_model"]["tinj_mode"])
    bers = [float(x) for x in (args.bers.split(",") if args.bers else cfg["fault_model"]["ber"])]
    seeds = [int(x) for x in (args.seeds.split(",") if args.seeds else cfg["fault_model"]["realizations_ids"])]
    master_seed = int(cfg.get("master_seed", 17))
    prompts = list(cfg.get("requests", {}).get("prompts", ["Hello"]))

    dump_json(
        root / "run_manifest.json",
        {
            "model_name": MODEL_NAME,
            "injector_version": INJECTOR_VERSION,
            "config": cfg,
            "tinj_mode": tinj_mode,
            "bers": bers,
            "realizations": seeds,
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    out = root / "raw" / f"results-gpu{int(args.gpu)}.jsonl"
    rec_path = root / "raw" / f"fault_records-gpu{int(args.gpu)}.jsonl"
    for i, prompt in enumerate(prompts):
        request_id = f"req-{i}"
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        prompt_ids = encoded["input_ids"].to(model.device if hasattr(model, "device") else device)
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)

        clean = run_request(
            model,
            prompt_ids,
            request_id=request_id,
            ber=0.0,
            t_decode=t_decode,
            tinj_mode=tinj_mode,
            scheme="unprotected",
            realization_id=0,
            master_seed=master_seed,
            space=space,
            gqa=gqa,
            tinj=1,
        )
        append_jsonl(out, result_payload(clean, extra={"role": "clean"}))

        for ber in bers:
            if ber == 0.0:
                continue
            for rid in seeds:
                pair = paired_schemes(
                    model,
                    prompt_ids,
                    request_id=request_id,
                    ber=float(ber),
                    t_decode=t_decode,
                    tinj_mode=tinj_mode,
                    realization_id=int(rid),
                    master_seed=master_seed,
                    space=space,
                    gqa=gqa,
                )
                u, a = pair["unprotected"], pair["abft"]
                extra_u = {
                    "role": "unprotected",
                    "clean_generated_ids": clean.generated_ids,
                    "output_changed": u.generated_ids != clean.generated_ids,
                }
                extra_a = {
                    "role": "abft",
                    "clean_generated_ids": clean.generated_ids,
                    "output_changed": a.generated_ids != clean.generated_ids,
                    "matched_unprotected_record": (
                        u.record is not None
                        and a.record is not None
                        and u.record.index_digest == a.record.index_digest
                        and u.record.tinj == a.record.tinj
                    ),
                }
                append_jsonl(out, result_payload(u, extra=extra_u))
                append_jsonl(out, result_payload(a, extra=extra_a))
                if u.record is not None:
                    append_jsonl(rec_path, u.record.to_json())
                LOG.info(
                    "request=%s ber=%g F%s tinj=%s det_u=%s det_a=%s repair=%s",
                    request_id,
                    ber,
                    rid,
                    u.tinj,
                    u.detected,
                    a.detected,
                    a.repaired,
                )


def cmd_aggregate(cfg: dict[str, Any]) -> None:
    root = resolve_output_root(cfg)
    setup_logging(root / "logs" / "aggregate.log")
    if cfg.get("data", {}).get("reuse_manifests"):
        from .runmeta import verify_manifest_dir, verify_run_manifest

        manifest_meta = verify_manifest_dir(resolve_manifest_dir(cfg, root))
        verify_run_manifest(
            root,
            experiment=str(cfg.get("experiment", "memory_fault")),
            cfg=cfg,
            manifest_meta=manifest_meta,
            injector_version=INJECTOR_VERSION,
        )
    raw = root / "raw"
    eval_rows = load_eval_rows(raw)
    if eval_rows:
        tagged = attach_clean_baseline(eval_rows)
        table = accuracy_summary(tagged)
        dump_json(root / "aggregated" / "accuracy_by_seed.json", table)
        csv_path = root / "aggregated" / "accuracy_by_seed.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        if table:
            keys = list(table[0].keys())
            with csv_path.open("w", encoding="utf-8") as f:
                f.write(",".join(keys) + "\n")
                for row in table:
                    f.write(",".join(str(row[k]) for k in keys) + "\n")
        LOG.info("wrote accuracy tables n_rows=%d", len(table))

    from .fault_record import FaultLocation, FaultRecord
    import numpy as np

    records = []
    for path in sorted(raw.glob("fault_records-*.jsonl")):
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                loc = [FaultLocation(*tuple(x)) for x in obj.get("locations", [])]
                records.append(
                    FaultRecord(
                        request_id=obj["request_id"],
                        realization_id=int(obj["realization_id"]),
                        ber=float(obj["ber"]),
                        tinj=int(obj["tinj"]),
                        t_decode=int(obj["t_decode"]),
                        rho=float(obj["rho"]),
                        n_valid_kv_bits=int(obj["n_valid_kv_bits"]),
                        n_fault=int(obj["n_fault"]),
                        ber_obs=float(obj["ber_obs"]),
                        n_tokens_at_tinj=int(obj["n_tokens_at_tinj"]),
                        indices=np.asarray(obj.get("indices", []), dtype=np.int64),
                        locations=loc,
                        flips_by_bit_class=obj.get("flips_by_bit_class", {}),
                        n_physical_faults=int(obj.get("n_physical_faults", obj["n_fault"])),
                        n_q_head_exposures=int(obj.get("n_q_head_exposures", 0)),
                        index_digest=str(obj.get("index_digest", "")),
                    )
                )
    if records:
        summary = summarize_records(records)
        dump_json(root / "aggregated" / "fault_summary.json", summary)
        LOG.info("wrote %s", root / "aggregated" / "fault_summary.json")
    if not eval_rows and not records:
        raise FileNotFoundError(f"no eval/fault files under {raw}")


def main(argv: list[str] | None = None) -> None:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", type=Path, default=PACKAGE_ROOT / "config.yaml")
    parser = argparse.ArgumentParser(
        description="KV Cache snapshot storage-error experiment",
        parents=[shared],
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("synthetic", parents=[shared])
    p_man = sub.add_parser("make-manifest", parents=[shared])
    p_man.add_argument("--smoke", action="store_true")
    p_eval = sub.add_parser("eval", parents=[shared])
    p_eval.add_argument("--gpu", type=int, default=0)
    p_eval.add_argument("--device", type=int, default=None)
    p_eval.add_argument("--n-gpus", type=int, default=None)
    p_eval.add_argument("--smoke", action="store_true")
    p_eval.add_argument("--benchmarks", type=str, default="")
    p_eval.add_argument("--bers", type=str, default="")
    p_eval.add_argument("--seeds", type=str, default="")
    p_eval.add_argument("--tinj-mode", type=str, default="")
    p_eval.add_argument("--schemes", type=str, default="")
    p_run = sub.add_parser("run", parents=[shared])
    p_run.add_argument("--gpu", type=int, default=0)
    p_run.add_argument("--device", type=int, default=None)
    p_run.add_argument("--bers", type=str, default="")
    p_run.add_argument("--seeds", type=str, default="")
    p_run.add_argument("--tinj-mode", type=str, default="")
    sub.add_parser("aggregate", parents=[shared])
    sub.add_parser("plot", parents=[shared])

    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    if args.cmd == "synthetic":
        cmd_synthetic(cfg)
    elif args.cmd == "make-manifest":
        cmd_make_manifest(cfg, smoke=bool(args.smoke))
    elif args.cmd == "eval":
        cmd_eval(cfg, args)
    elif args.cmd == "run":
        cmd_run(cfg, args)
    elif args.cmd == "aggregate":
        cmd_aggregate(cfg)
    elif args.cmd == "plot":
        from .plot import main as plot_main

        plot_main(["--config", str(args.config)])
    else:
        raise SystemExit(f"unknown command {args.cmd}")


if __name__ == "__main__":
    main()
