"""Paper figure for the unified FP16 storage x compute joint-BER experiment.

Only the 3x3 accuracy heatmap is produced (the paper needs only this figure).
Rows are completeness-checked against the frozen canonical manifest first.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import INJECTOR_VERSION

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
MEM_ROOT = REPO_ROOT / "EXP-memory-fault"
for _p in (REPO_ROOT, MEM_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.runmeta import (  # noqa: E402
    load_config_file,
    load_manifest_ids,
    resolve_path,
    verify_manifest_dir,
    verify_run_manifest,
)
from viz import style as vstyle  # noqa: E402

from .stats import (  # noqa: E402
    BENCH_LABEL,
    BENCH_ORDER,
    load_eval_rows,
    summarize_grid,
    validate_rows_for_config,
)


def _output_root(cfg: dict[str, Any]) -> Path:
    raw = cfg.get("output", {}).get("root")
    if raw:
        return resolve_path(PACKAGE_ROOT, raw)
    return PACKAGE_ROOT / "artifacts" / "full"


def _manifest_dir(cfg: dict[str, Any], root: Path) -> Path:
    raw = cfg.get("data", {}).get("reuse_manifests") or cfg.get("data", {}).get("canonical_manifests")
    if raw:
        return resolve_path(PACKAGE_ROOT, str(raw))
    return (root / "manifests").resolve()


def _lookup(table: list[dict[str, Any]], bench: str, ber_s: float, ber_c: float) -> dict[str, Any]:
    for row in table:
        if (
            row["benchmark"] == bench
            and abs(float(row["ber_s"]) - float(ber_s)) < 1e-18
            and abs(float(row["ber_c"]) - float(ber_c)) < 1e-18
        ):
            return row
    raise KeyError(f"missing {bench} S={ber_s} C={ber_c}")


def _heatmap_text(face_rgba: tuple[float, ...]) -> str:
    """Choose black/white text with the higher luminance contrast."""

    def _rel_lum(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (_rel_lum(float(x)) for x in face_rgba[:3])
    bg = 0.2126 * r + 0.7152 * g + 0.0722 * b
    black = 0.0
    white = 1.0
    return "#111111" if abs(bg - black) >= abs(white - bg) else "#FFFFFF"


def plot_heatmap(table: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    vstyle.apply_style()
    benches = [b for b in BENCH_ORDER if any(r["benchmark"] == b for r in table)]
    ber_s = sorted({float(r["ber_s"]) for r in table})
    ber_c = sorted({float(r["ber_c"]) for r in table})
    n_s, n_c = len(ber_s), len(ber_c)

    clean_rows = [r for r in table if float(r["ber_s"]) == 0.0 and float(r["ber_c"]) == 0.0]
    n_item = int(clean_rows[0]["n"]) if clean_rows else 0
    n_items_all = {int(r["n"]) for r in table}
    n_label = str(n_item) if len(n_items_all) == 1 else "/".join(
        str(int(_lookup(table, b, 0.0, 0.0)["n"])) for b in benches
    )
    n_seeds = max((int(r["n_seeds"]) for r in table if float(r["ber_s"]) + float(r["ber_c"]) > 0.0), default=1)

    fig, axes = plt.subplots(1, len(benches), figsize=(11.8, 3.65), sharey=False)
    fig.subplots_adjust(left=0.055, right=0.895, top=0.84, bottom=0.24, wspace=0.42)
    if len(benches) == 1:
        axes = [axes]

    cmap = plt.get_cmap("cividis")
    norm = Normalize(vmin=0.0, vmax=100.0)
    last_mesh = None
    for ax, bench in zip(axes, benches):
        acc = np.zeros((n_s, n_c))
        for i, s in enumerate(ber_s):
            for j, c in enumerate(ber_c):
                acc[i, j] = 100.0 * float(_lookup(table, bench, s, c)["accuracy_mean"])
        last_mesh = ax.pcolormesh(
            np.arange(n_c + 1),
            np.arange(n_s + 1),
            acc,
            cmap=cmap,
            norm=norm,
            edgecolors="white",
            linewidths=1.4,
            shading="flat",
        )
        ax.set_xticks(np.arange(n_c) + 0.5, [vstyle.ber_tick(x) for x in ber_c])
        ax.set_yticks(np.arange(n_s) + 0.5, [vstyle.ber_tick(x) for x in ber_s])
        ax.set_aspect("equal")
        ax.set_xlim(0, n_c)
        ax.set_ylim(0, n_s)
        ax.set_xlabel(r"$BER_C$  (compute)")
        ax.set_ylabel(r"$BER_S$  (storage)")
        ax.set_title(BENCH_LABEL[bench], pad=9)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(n_s):
            for j in range(n_c):
                val = float(acc[i, j])
                face = cmap(norm(val))
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    f"{val:.0f}",
                    ha="center",
                    va="center",
                    fontsize=11.0,
                    fontweight="medium",
                    color=_heatmap_text(face),
                )

    cax = fig.add_axes([0.925, 0.25, 0.014, 0.52])
    cb = fig.colorbar(last_mesh, cax=cax)
    cb.set_label("Accuracy (%)")
    cb.set_ticks([0, 25, 50, 75, 100])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2.0, width=0.6)

    fig.text(
        0.5,
        0.025,
        (
            "Qwen3-8B FP16, unprotected storage + compute faults. "
            f"Each cell: mean accuracy over {n_seeds} realizations; $n$ = {n_label} items per benchmark. "
            r"$BER_S$: KV snapshot storage; $BER_C$: decode compute ($S{=}QK^{T}$, $O{=}PV$). "
            "Numerical failures counted as incorrect."
        ),
        ha="center",
        va="bottom",
        fontsize=7.9,
        color=vstyle.MUTED,
    )
    return vstyle.save_figure(fig, out_dir, "joint_accuracy_heatmap")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PACKAGE_ROOT / "configs" / "run_fp16.yaml")
    args = parser.parse_args(argv)

    cfg = load_config_file(args.config)
    root = _output_root(cfg)
    manifest_dir = _manifest_dir(cfg, root)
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
        raise FileNotFoundError(f"no eval rows under {root / 'raw'}")
    validate_rows_for_config(rows, manifest_ids=manifest_ids, cfg=cfg)
    table = summarize_grid(rows)
    fig_dir = root / "figures"
    paths = plot_heatmap(table, fig_dir)
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
