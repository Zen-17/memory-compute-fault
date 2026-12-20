"""Pure-Python completeness checks for evaluation rows.

No torch / GPU dependency: these helpers are shared by plotting scripts and by
the standalone verification tool so a partial run can never be silently plotted.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping, Sequence


def _fmt_key(key: tuple) -> str:
    return "(" + ", ".join(str(x) for x in key) + ")"


def validate_memory_rows(
    rows: Sequence[dict[str, Any]],
    *,
    manifest_ids: Mapping[str, Sequence[str]],
    bers: Iterable[float],
    seeds: Iterable[int],
    scheme: str = "unprotected",
) -> dict[str, Any]:
    """Require exactly one row per (benchmark, sample, BER, realization)."""
    ber_list = [float(b) for b in bers]
    seed_list = [int(s) for s in seeds]

    expected: dict[tuple[str, float, int], set[str]] = {}
    for bench, ids in manifest_ids.items():
        ids_set = {str(x) for x in ids}
        for ber in ber_list:
            rids = [0] if ber == 0.0 else seed_list
            for rid in rids:
                expected[(str(bench), float(ber), int(rid))] = ids_set

    groups: dict[tuple[str, float, int], list[str]] = defaultdict(list)
    unexpected: Counter = Counter()
    for r in rows:
        sch = str(r.get("scheme", ""))
        bench = str(r.get("benchmark", ""))
        try:
            ber = float(r.get("ber", 0.0))
            rid = int(r.get("realization_id", 0))
        except (TypeError, ValueError):
            unexpected[("bad-numeric", bench, sch)] += 1
            continue
        if sch != scheme:
            unexpected[("scheme", sch)] += 1
            continue
        key = (bench, ber, rid)
        if key not in expected:
            unexpected[key] += 1
            continue
        groups[key].append(str(r.get("sample_id", "")))

    errors: list[str] = []
    if unexpected:
        errors.append(f"unexpected rows (first 8): {list(unexpected.items())[:8]}")
    for key, ids in sorted(expected.items()):
        got = groups.get(key, [])
        if not got:
            errors.append(f"{_fmt_key(key)}: missing entire cell (expected n={len(ids)})")
            continue
        counts = Counter(got)
        dups = [sid for sid, c in counts.items() if c > 1]
        got_set = set(got)
        missing = ids - got_set
        extra = got_set - ids
        if dups or missing or extra or len(got) != len(ids):
            errors.append(
                f"{_fmt_key(key)}: expected n={len(ids)}, rows={len(got)}, unique={len(got_set)}, "
                f"duplicates={dups[:4]}, missing={len(missing)}, extra={len(extra)}"
            )
    if errors:
        raise ValueError("memory eval rows incomplete/inconsistent:\n" + "\n".join(errors[:25]))
    return {"cells": len(expected), "rows": len(rows)}


def validate_grid_rows(
    rows: Sequence[dict[str, Any]],
    *,
    manifest_ids: Mapping[str, Sequence[str]],
    ber_s_list: Iterable[float],
    ber_c_list: Iterable[float],
    paths: Sequence[str] = ("both",),
    seeds: Iterable[int],
) -> dict[str, Any]:
    """Require the full storage x compute x path x seed grid for every benchmark.

    Mirrors ``joint.experiment.iter_cells``:
      (0, 0)      -> path "clean", realization 0
      (S>0, C=0)  -> path "both", realizations=seeds
      otherwise   -> each configured path, realizations=seeds
    """
    bs_list = [float(x) for x in ber_s_list]
    bc_list = [float(x) for x in ber_c_list]
    seed_list = [int(s) for s in seeds]
    path_list = [str(p) for p in paths] or ["both"]

    expected: dict[tuple[str, float, float, str, int], set[str]] = {}
    for bench, ids in manifest_ids.items():
        ids_set = {str(x) for x in ids}
        for bs in bs_list:
            for bc in bc_list:
                if bs == 0.0 and bc == 0.0:
                    cell_paths, rids = ["clean"], [0]
                elif bc == 0.0:
                    cell_paths, rids = ["both"], seed_list
                else:
                    cell_paths, rids = path_list, seed_list
                for path in cell_paths:
                    for rid in rids:
                        expected[(str(bench), float(bs), float(bc), str(path), int(rid))] = ids_set

    groups: dict[tuple[str, float, float, str, int], list[str]] = defaultdict(list)
    unexpected: Counter = Counter()
    for r in rows:
        bench = str(r.get("benchmark", ""))
        path = str(r.get("path") or "")
        try:
            bs = float(r.get("ber_s", 0.0))
            bc = float(r.get("ber_c", 0.0))
            rid = int(r.get("realization_id", 0))
        except (TypeError, ValueError):
            unexpected[("bad-numeric", bench, path)] += 1
            continue
        if path not in {"clean", "both", "qK", "pV"}:
            # legacy rows without path cannot be validated
            path = "clean" if (bs == 0.0 and bc == 0.0) else "both"
        key = (bench, bs, bc, path, rid)
        if key not in expected:
            unexpected[key] += 1
            continue
        groups[key].append(str(r.get("sample_id", "")))

    errors: list[str] = []
    if unexpected:
        errors.append(f"unexpected rows (first 8): {list(unexpected.items())[:8]}")
    for key, ids in sorted(expected.items()):
        got = groups.get(key, [])
        if not got:
            errors.append(f"{_fmt_key(key)}: missing entire cell (expected n={len(ids)})")
            continue
        counts = Counter(got)
        dups = [sid for sid, c in counts.items() if c > 1]
        got_set = set(got)
        missing = ids - got_set
        extra = got_set - ids
        if dups or missing or extra or len(got) != len(ids):
            errors.append(
                f"{_fmt_key(key)}: expected n={len(ids)}, rows={len(got)}, unique={len(got_set)}, "
                f"duplicates={dups[:4]}, missing={len(missing)}, extra={len(extra)}"
            )
    if errors:
        raise ValueError("grid eval rows incomplete/inconsistent:\n" + "\n".join(errors[:25]))
    return {"cells": len(expected), "rows": len(rows)}
