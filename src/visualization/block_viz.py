"""
src/visualization/block_viz.py
───────────────────────────────
2D/3D visualization of block models and pit limits.

Requires matplotlib and optionally plotly for interactive plots.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from src.models.block_model import BlockModel
from src.solvers.base_solver import Solution


# ─────────────────────────────────────────────────────────────────────────────
# 2D cross-section plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_cross_section(
    block_model: BlockModel,
    solution: Optional[Solution] = None,
    y_slice: Optional[int] = None,
    figsize: tuple = (14, 7),
    title: Optional[str] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot a 2D cross-section (X-Z plane) of the block model.

    Blocks are coloured by:
      - Green  = ore block (value > 0) in pit
      - Red    = waste block in pit
      - White  = not extracted
      - Grey   = not in solution scope

    Parameters
    ----------
    block_model : BlockModel
    solution : Solution, optional
        If provided, extracted blocks are highlighted.
    y_slice : int, optional
        Which y-row to slice. Defaults to middle row.
    figsize : tuple
    title : str, optional
    save_path : str, optional
        If given, save figure to this path.

    Returns
    -------
    plt.Figure
    """
    bm = block_model

    # Determine y-slice
    all_y = list({b.y for b in bm.blocks.values()})
    if y_slice is None:
        y_slice = sorted(all_y)[len(all_y) // 2]

    slice_blocks = [b for b in bm.blocks.values() if b.y == y_slice]
    if not slice_blocks:
        raise ValueError(f"No blocks found at y={y_slice}")

    pit_set: Set[int] = set(solution.extracted_blocks) if solution else set()

    # Determine grid extent
    xs = [b.x for b in slice_blocks]
    zs = [b.z for b in slice_blocks]
    x_min, x_max = min(xs), max(xs)
    z_min, z_max = min(zs), max(zs)

    fig, ax = plt.subplots(figsize=figsize)

    for block in slice_blocks:
        in_pit = block.block_id in pit_set
        is_ore = block.value > 0

        if in_pit and is_ore:
            color = "#2ecc71"   # green = ore in pit
            edge = "#27ae60"
        elif in_pit and not is_ore:
            color = "#e74c3c"   # red = waste in pit
            edge = "#c0392b"
        elif not in_pit and is_ore:
            color = "#bdc3c7"   # grey-blue = ore left behind
            edge = "#95a5a6"
        else:
            color = "#ecf0f1"   # light grey = waste not extracted
            edge = "#bdc3c7"

        rect = mpatches.Rectangle(
            (block.x - 0.45, block.z - 0.45),
            0.9, 0.9,
            linewidth=0.5,
            edgecolor=edge,
            facecolor=color,
            alpha=0.85,
        )
        ax.add_patch(rect)

    ax.set_xlim(x_min - 1, x_max + 1)
    ax.set_ylim(z_min - 1, z_max + 1)
    ax.set_xlabel("Column (X)", fontsize=11)
    ax.set_ylabel("Bench / Depth (Z) — 0 = surface", fontsize=11)
    ax.set_title(title or f"Block Model Cross-Section: {bm.name} | y={y_slice}", fontsize=13)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#2ecc71", label="Ore — extracted"),
        mpatches.Patch(facecolor="#e74c3c", label="Waste — extracted"),
        mpatches.Patch(facecolor="#bdc3c7", label="Ore — not extracted"),
        mpatches.Patch(facecolor="#ecf0f1", label="Waste — not extracted"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=9)
    ax.invert_yaxis()  # Depth increases downward
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[VIZ] Saved → {save_path}")

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Block value heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_value_heatmap(
    block_model: BlockModel,
    bench: int = 0,
    figsize: tuple = (10, 8),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Heatmap of block values at a specific bench level.

    Parameters
    ----------
    block_model : BlockModel
    bench : int
        Bench index (z value) to plot.
    """
    bm = block_model
    bench_blocks = [b for b in bm.blocks.values() if b.z == bench]

    if not bench_blocks:
        raise ValueError(f"No blocks at bench z={bench}")

    xs = [b.x for b in bench_blocks]
    ys = [b.y for b in bench_blocks]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    grid = np.full((y_max - y_min + 1, x_max - x_min + 1), np.nan)
    for b in bench_blocks:
        grid[b.y - y_min, b.x - x_min] = b.value

    fig, ax = plt.subplots(figsize=figsize)
    vmax = np.nanpercentile(np.abs(grid[~np.isnan(grid)]), 95) if not np.all(np.isnan(grid)) else 1.0
    im = ax.imshow(grid, cmap="RdYlGn", vmin=-vmax, vmax=vmax, origin="lower", aspect="auto")
    plt.colorbar(im, ax=ax, label="Block Economic Value")
    ax.set_title(f"Block Value Heatmap — {bm.name} | Bench z={bench}", fontsize=13)
    ax.set_xlabel("Column (X)", fontsize=11)
    ax.set_ylabel("Row (Y)", fontsize=11)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[VIZ] Saved → {save_path}")

    return fig
