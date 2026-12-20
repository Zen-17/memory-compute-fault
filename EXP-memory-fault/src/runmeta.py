"""Shared helpers for isolated runs, manifest hashing and crash-tolerant JSONL.

The module is deliberately dependency-light (stdlib only at import time) so it can
be used by the memory-fault, compute-fault and joint-fault experiments alike.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


# ---------------------------------------------------------------------------
# Config loading / environment expansion
# ---------------------------------------------------------------------------

def expand_env_str(value: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        raise KeyError(f"environment variable {name!r} is not set and has no default")

    return _ENV_RE.sub(_repl, value)


def expand_env(obj: Any) -> Any:
    if isinstance(obj, str):
        return expand_env_str(obj)
    if isinstance(obj, list):
        return [expand_env(v) for v in obj]
    if isinstance(obj, dict):
        return {k: expand_env(v) for k, v in obj.items()}
    return obj


def load_config_file(path: Path) -> dict[str, Any]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return expand_env(data)


def resolve_path(base: Path, value: str | Path) -> Path:
    p = Path(str(value))
    return p.resolve() if p.is_absolute() else (Path(base) / p).resolve()


# ---------------------------------------------------------------------------
# Hashing / atomic IO / crash-tolerant JSONL
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(
        Path(path),
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
    )


def iter_jsonl(path: Path, *, strict: bool = False) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a JSONL file.

    With ``strict=False`` malformed lines (e.g. a half-written tail after a
    killed worker) are skipped. Callers validate cell completeness afterwards,
    so a skipped row surfaces as a missing cell instead of corrupting results.
    """
    path = Path(path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                if strict:
                    raise ValueError(f"malformed JSONL at {path}:{lineno}") from None
                continue
            if isinstance(obj, dict):
                yield obj


def append_jsonl(path: Path, obj: Any) -> None:
    """Append one JSON object; heal a missing trailing newline left by a crash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    with path.open("a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write(payload)
        f.flush()


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------

def manifest_dir_for_config(cfg: dict[str, Any], package_root: Path, run_root: Path) -> Path:
    raw = cfg.get("data", {}).get("reuse_manifests") or cfg.get("data", {}).get("canonical_manifests")
    if raw:
        return resolve_path(package_root, str(raw))
    return (run_root / "manifests").resolve()


def load_manifest_meta(manifest_dir: Path) -> dict[str, Any]:
    meta_path = Path(manifest_dir) / "manifest_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"canonical manifest meta not found: {meta_path}. "
            "Build the canonical manifest first (python -m src.canonical --config configs/manifest_fp16.yaml)."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or "files" not in meta:
        raise ValueError(f"invalid manifest_meta.json: {meta_path}")
    return meta


def load_manifest_ids(manifest_dir: Path) -> dict[str, list[str]]:
    meta = load_manifest_meta(manifest_dir)
    out: dict[str, list[str]] = {}
    for bench, info in meta["files"].items():
        path = Path(manifest_dir) / str(info.get("jsonl", f"{bench}_samples.jsonl"))
        ids = [str(obj.get("sample_id", "")) for obj in iter_jsonl(path, strict=True)]
        if any(not sid for sid in ids):
            raise ValueError(f"empty sample_id in {path}")
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate sample_id in {path}")
        out[str(bench)] = ids
    return out


def verify_manifest_dir(manifest_dir: Path) -> dict[str, Any]:
    """Check manifest files against manifest_meta.json (hashes, counts, unique ids)."""
    manifest_dir = Path(manifest_dir)
    meta = load_manifest_meta(manifest_dir)
    files = meta.get("files", {})
    counts = meta.get("counts", {})
    if not files:
        raise ValueError(f"manifest_meta.json has no files: {manifest_dir}")
    for bench, info in files.items():
        jsonl_name = str(info.get("jsonl", f"{bench}_samples.jsonl"))
        path = manifest_dir / jsonl_name
        if not path.is_file():
            raise FileNotFoundError(f"manifest file missing: {path}")
        actual_sha = sha256_file(path)
        expected_sha = str(info.get("sha256", ""))
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(
                f"manifest hash mismatch for {path}: expected {expected_sha or '<none>'}, got {actual_sha}"
            )
        ids = [str(obj.get("sample_id", "")) for obj in iter_jsonl(path, strict=True)]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate sample_id in manifest {path}")
        n_expected = int(info.get("n", counts.get(bench, -1)))
        if n_expected >= 0 and len(ids) != n_expected:
            raise ValueError(f"manifest line count mismatch for {path}: expected {n_expected}, got {len(ids)}")
        if bench in counts and int(counts[bench]) != len(ids):
            raise ValueError(f"manifest count mismatch for {bench}: meta.counts={counts[bench]}, lines={len(ids)}")
    return meta


# ---------------------------------------------------------------------------
# Run manifest / signature
# ---------------------------------------------------------------------------

def package_versions() -> dict[str, Any]:
    import importlib

    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for name in ("torch", "transformers", "accelerate", "numpy", "datasets", "yaml", "matplotlib"):
        try:
            mod = importlib.import_module(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            out[name] = None
    try:
        import torch

        if torch.cuda.is_available():
            out["cuda"] = getattr(torch.version, "cuda", None)
            out["cuda_device_names"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
    except Exception:
        pass
    return out


def git_info(package_root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"commit": None, "dirty": None}
    try:
        root = Path(package_root)
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            info["commit"] = res.stdout.strip()
            status = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            info["dirty"] = bool(status.stdout.strip()) if status.returncode == 0 else None
    except Exception:
        pass
    return info


def run_signature(
    *,
    experiment: str,
    cfg: dict[str, Any],
    manifest_meta: dict[str, Any] | None,
    injector_version: str,
) -> str:
    payload = {
        "schema": 1,
        "experiment": str(experiment),
        "injector_version": str(injector_version),
        "config": cfg,
        "manifest": (
            None
            if manifest_meta is None
            else {
                "counts": manifest_meta.get("counts"),
                "files": {
                    k: {"jsonl": v.get("jsonl"), "sha256": v.get("sha256"), "n": v.get("n")}
                    for k, v in manifest_meta.get("files", {}).items()
                },
            }
        ),
    }
    return sha256_json(payload)


def ensure_run_manifest(
    run_root: Path,
    *,
    experiment: str,
    cfg: dict[str, Any],
    manifest_meta: dict[str, Any] | None,
    package_root: Path,
    injector_version: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create once, validate on every later worker; refuse a mismatching reuse."""
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    path = run_root / "run_manifest.json"
    signature = run_signature(
        experiment=experiment,
        cfg=cfg,
        manifest_meta=manifest_meta,
        injector_version=injector_version,
    )
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if str(existing.get("signature", "")) != signature:
            raise RuntimeError(
                f"run directory {run_root} already exists with a different signature. "
                "Refusing to mix runs: choose a new run tag (RUN_TAG=...) instead of reusing this directory."
            )
        return existing
    payload: dict[str, Any] = {
        "schema": 1,
        "experiment": str(experiment),
        "signature": signature,
        "config": cfg,
        "manifest": manifest_meta,
        "injector_version": str(injector_version),
        "environment": package_versions(),
        "git": git_info(package_root),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        payload["extra"] = extra
    atomic_write_json(path, payload)
    return payload


def verify_run_manifest(
    run_root: Path,
    *,
    experiment: str,
    cfg: dict[str, Any],
    manifest_meta: dict[str, Any] | None,
    injector_version: str,
) -> dict[str, Any]:
    path = Path(run_root) / "run_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"run_manifest.json missing under {run_root}")
    existing = json.loads(path.read_text(encoding="utf-8"))
    signature = run_signature(
        experiment=experiment,
        cfg=cfg,
        manifest_meta=manifest_meta,
        injector_version=injector_version,
    )
    if str(existing.get("signature", "")) != signature:
        raise RuntimeError(
            f"{path} signature mismatch: config/manifest/injector changed. Refusing to reuse this run directory."
        )
    return existing


def load_raw_eval_rows(raw_dir: Path) -> list[dict[str, Any]]:
    """Read every eval-*.jsonl row under raw_dir, skipping malformed lines."""
    rows: list[dict[str, Any]] = []
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        return rows
    for path in sorted(raw_dir.glob("eval-*.jsonl")):
        rows.extend(iter_jsonl(path, strict=False))
    return rows
