"""Clean paper figures: grouped bars + a spaced 3x3 accuracy heatmap."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from .experiment import PACKAGE_ROOT, load_yaml, resolve_output_root
from .stats import BENCH_LABEL, BENCH_ORDER, load_eval_rows, summarize_grid, write_summary

BENCH_COLOR = {
    "commonsense_qa": "#2B6FA3",
    "hellaswag": "#E39B1A",
    "mmlu": "#2E8F4A",
}


def _apply_style() -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.linewidth": 0.8,
            "figure.dpi": 140,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _lighten(color: str, factor: float = 0.55) -> tuple[float, float, float]:
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(color)
    return (r + (1.0 - r) * factor, g + (1.0 - g) * factor, b + (1.0 - b) * factor)


def _ber_tick(ber: float) -> str:
    if float(ber) == 0.0:
        return "Clean"
    return rf"$10^{{{int(round(np.log10(float(ber))))}}}$"


def _save(fig, out_dir: Path, name: str) -> list[Path]:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    fig.savefig(paths[0], bbox_inches="tight", pad_inches=0.08)
    fig.savefig(paths[1], dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return paths


def _lookup(table: list[dict[str, Any]], bench: str, ber_s: float, ber_c: float) -> dict[str, Any]:
    for row in table:
        if (
            row["benchmark"] == bench
            and abs(float(row["ber_s"]) - float(ber_s)) < 1e-18
            and abs(float(row["ber_c"]) - float(ber_c)) < 1e-18
        ):
            return row
    raise KeyError(f"missing {bench} S={ber_s} C={ber_c}")


def plot_marginals(table: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    benches = [b for b in BENCH_ORDER if any(r["benchmark"] == b for r in table)]
    bers = sorted({float(r["ber_s"]) for r in table} | {float(r["ber_c"]) for r in table})
    fig, axes = plt.subplots(1, len(benches), figsize=(9.6, 3.35), sharey=True)
    fig.subplots_adjust(wspace=0.22, top=0.82, bottom=0.16, left=0.06, right=0.99)
    if len(benches) == 1:
        axes = [axes]

    x = np.arange(len(bers), dtype=float)
    width = 0.24
    for ax, bench in zip(axes, benches):
        color = BENCH_COLOR[bench]
        clean = 100.0 * float(_lookup(table, bench, 0.0, 0.0)["accuracy_mean"])
        storage, compute, joint = [], [], []
        for ber in bers:
            if ber == 0.0:
                storage.append(clean)
                compute.append(clean)
                joint.append(clean)
                continue
            storage.append(100.0 * float(_lookup(table, bench, ber, 0.0)["accuracy_mean"]))
            compute.append(100.0 * float(_lookup(table, bench, 0.0, ber)["accuracy_mean"]))
            joint.append(100.0 * float(_lookup(table, bench, ber, ber)["accuracy_mean"]))
        ax.bar(x - width, storage, width=width, color=color, edgecolor="white", linewidth=0.4, zorder=3)
        ax.bar(
            x,
            compute,
            width=width,
            color=_lighten(color, 0.48),
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        ax.bar(
            x + width,
            joint,
            width=width,
            facecolor="white",
            edgecolor=color,
            linewidth=1.05,
            hatch="////",
            zorder=3,
        )
        ax.set_xticks(x, [_ber_tick(b) for b in bers])
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(BENCH_LABEL[bench], pad=8)
        ax.set_xlabel(r"$BER$")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#E6E6E6", linewidth=0.7, zorder=0)

    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(
        handles=[
            Patch(facecolor="#555555", edgecolor="none", label="Storage-only"),
            Patch(facecolor=_lighten("#555555", 0.48), edgecolor="none", label="Compute-only"),
            Patch(facecolor="white", edgecolor="#555555", hatch="////", label="Joint (S = C)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=3,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.6,
        handletextpad=0.5,
    )
    return _save(fig, out_dir, "joint_marginal_accuracy")


def plot_heatmap(table: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib import patheffects as pe
    from matplotlib.colors import Normalize

    benches = [b for b in BENCH_ORDER if any(r["benchmark"] == b for r in table)]
    ber_s = sorted({float(r["ber_s"]) for r in table})
    ber_c = sorted({float(r["ber_c"]) for r in table})
    n_s, n_c = len(ber_s), len(ber_c)

    fig, axes = plt.subplots(1, len(benches), figsize=(12.2, 3.85), sharey=False)
    fig.subplots_adjust(wspace=0.48, top=0.86, bottom=0.20, left=0.06, right=0.90)
    if len(benches) == 1:
        axes = [axes]

    cmap = plt.get_cmap("YlGnBu")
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
            linewidths=1.6,
            shading="flat",
        )
        ax.set_xticks(np.arange(n_c) + 0.5, [_ber_tick(x) for x in ber_c])
        ax.set_yticks(np.arange(n_s) + 0.5, [_ber_tick(x) for x in ber_s])
        ax.set_aspect("equal")
        ax.set_xlim(0, n_c)
        ax.set_ylim(0, n_s)
        ax.set_xlabel(r"$BER_C$  (compute)")
        ax.set_ylabel(r"$BER_S$  (storage)")
        ax.set_title(BENCH_LABEL[bench], pad=10)
        ax.tick_params(length=0, labelleft=True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(n_s):
            for j in range(n_c):
                val = acc[i, j]
                r, g, b, _ = cmap(norm(val))
                luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
                light_bg = luminance >= 0.45
                face = "#1A1A1A" if light_bg else "#FFFFFF"
                stroke = "#FFFFFF" if light_bg else "#1A1A1A"
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    f"{val:.0f}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color=face,
                    path_effects=[
                        pe.Stroke(linewidth=2.4, foreground=stroke),
                        pe.Normal(),
                    ],
                )

    cax = fig.add_axes([0.925, 0.24, 0.016, 0.54])
    cb = fig.colorbar(last_mesh, cax=cax)
    cb.set_label("Accuracy (%)")
    cb.set_ticks([0, 25, 50, 75, 100])
    cb.outline.set_visible(False)
    fig.text(
        0.48,
        0.015,
        r"$BER_S$: storage bit-error rate (KV cache);"
        r"    $BER_C$: compute bit-error rate (decode attention $S{=}QK^{T}$, $O{=}PV$).",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#333333",
    )
    return _save(fig, out_dir, "joint_accuracy_heatmap")


def plot_3d_bars(table: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, Normalize

    benches = [b for b in BENCH_ORDER if any(r["benchmark"] == b for r in table)]
    ber_s = sorted({float(r["ber_s"]) for r in table})
    ber_c = sorted({float(r["ber_c"]) for r in table})
    n_s, n_c = len(ber_s), len(ber_c)

    cmap = plt.get_cmap("YlGnBu")
    norm = Normalize(vmin=0.0, vmax=100.0)
    light = LightSource(azdeg=315, altdeg=48)
    dx = dy = 0.68
    inset = (1.0 - dx) / 2.0

    fig = plt.figure(figsize=(13.6, 4.7))
    axes = [fig.add_subplot(1, len(benches), i + 1, projection="3d") for i in range(len(benches))]
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.07, wspace=0.04)

    for ax, bench in zip(axes, benches):
        acc = np.zeros((n_s, n_c))
        for i, s in enumerate(ber_s):
            for j, c in enumerate(ber_c):
                acc[i, j] = 100.0 * float(_lookup(table, bench, s, c)["accuracy_mean"])

        # Camera at +x/+y, so Clean/Clean (0,0) sits in the far inner corner.
        for i in range(n_s):
            for j in range(n_c):
                val = float(acc[i, j])
                ax.bar3d(
                    j + inset,
                    i + inset,
                    0.0,
                    dx,
                    dy,
                    max(val, 0.8),
                    color=cmap(norm(val)),
                    edgecolor="#1A1A1A",
                    linewidth=0.7,
                    shade=True,
                    lightsource=light,
                    zsort="average",
                )

        ax.set_xticks(np.arange(n_c) + 0.5, [_ber_tick(x) for x in ber_c])
        ax.set_yticks(np.arange(n_s) + 0.5, [_ber_tick(x) for x in ber_s])
        ax.set_zlim(0, 100)
        ax.set_zticks([0, 25, 50, 75, 100])
        ax.set_xlabel(r"$BER_C$  (compute)", labelpad=12)
        ax.set_ylabel(r"$BER_S$  (storage)", labelpad=12)
        ax.set_zlabel("Accuracy (%)", labelpad=8)
        ax.set_title(BENCH_LABEL[bench], pad=8)
        ax.view_init(elev=26, azim=45)
        ax.set_proj_type("ortho")
        ax.set_box_aspect((1.0, 1.0, 0.82))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor("#F4F4F4")
            axis.pane.set_edgecolor("#BDBDBD")
            axis.pane.set_alpha(1.0)
            axis._axinfo["grid"]["color"] = (0.62, 0.62, 0.62, 0.9)
            axis._axinfo["grid"]["linewidth"] = 0.55
        ax.tick_params(axis="both", which="major", pad=3, labelsize=8.5)

    fig.text(
        0.50,
        0.01,
        r"$BER_S$: storage bit-error rate (KV cache);"
        r"    $BER_C$: compute bit-error rate (decode attention $S{=}QK^{T}$, $O{=}PV$).",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#333333",
    )
    return _save(fig, out_dir, "joint_accuracy_3d")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PACKAGE_ROOT / "config.yaml")
    args = parser.parse_args(argv)
    _apply_style()
    cfg = load_yaml(args.config)
    root = resolve_output_root(cfg)
    rows = load_eval_rows(root / "raw")
    if not rows:
        raise FileNotFoundError(f"no eval rows under {root / 'raw'}")
    table = summarize_grid(rows)
    fig_dir = root / "figures"
    write_summary(table, fig_dir)
    paths = []
    paths.extend(plot_marginals(table, fig_dir))
    paths.extend(plot_heatmap(table, fig_dir))
    paths.extend(plot_3d_bars(table, fig_dir))
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
