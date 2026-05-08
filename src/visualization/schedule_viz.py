"""
src/visualization/schedule_viz.py
───────────────────────────────────
Visualization tools for PCPSP schedules:
  - Cashflow / NPV per period bar chart
  - Mining tonnage per period
  - Blocks extracted per period (stacked by ore/waste)
"""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from src.models.block_model import BlockModel
from src.models.pcpsp_model import PCPSPInstance
from src.solvers.base_solver import Solution
from src.utils.npv import compute_period_cashflows, compute_mining_tonnage_per_period


def plot_cashflow(
    solution: Solution,
    instance: PCPSPInstance,
    block_model: BlockModel,
    figsize: tuple = (13, 5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Bar chart of discounted vs. undiscounted cash flow per period.
    """
    T = instance.n_periods
    mill_dest = instance.destinations[0] if instance.destinations else "dest_0"
    block_vals = instance.block_values_by_dest.get(mill_dest, {})

    cashflows = compute_period_cashflows(
        solution.schedule,
        block_vals,
        instance.discount_rate,
        T,
    )

    periods = np.arange(1, T + 1)
    fig, ax = plt.subplots(figsize=figsize)

    width = 0.4
    ax.bar(periods - width / 2, cashflows[:, 0], width, label="Undiscounted", color="#3498db", alpha=0.8)
    ax.bar(periods + width / 2, cashflows[:, 1], width, label="Discounted", color="#e74c3c", alpha=0.8)

    cumulative_npv = np.cumsum(cashflows[:, 1])
    ax2 = ax.twinx()
    ax2.plot(periods, cumulative_npv, "k--o", linewidth=2, markersize=5, label=f"Cumulative NPV")
    ax2.set_ylabel("Cumulative NPV", fontsize=11, color="black")

    ax.set_xlabel("Period", fontsize=11)
    ax.set_ylabel("Cash Flow", fontsize=11)
    ax.set_title(f"Cash Flow Profile — {instance.name} | {solution.solver_name}", fontsize=13)
    ax.set_xticks(periods)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="-")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[VIZ] Saved → {save_path}")

    return fig


def plot_mining_profile(
    solution: Solution,
    instance: PCPSPInstance,
    block_model: BlockModel,
    figsize: tuple = (13, 5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Bar chart of mining tonnage per period with constraint limits overlaid.
    """
    T = instance.n_periods
    block_tonnages = {bid: bm.tonnage for bid, bm in block_model.blocks.items()}

    tonnage = compute_mining_tonnage_per_period(solution.schedule, block_tonnages, T)
    periods = np.arange(1, T + 1)

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(periods, tonnage, color="#9b59b6", alpha=0.8, label="Mining Tonnage")

    # Overlay capacity bounds
    for mc in instance.mining_constraints:
        if mc.upper_bounds:
            ubs = [mc.upper_bounds[t] if t < len(mc.upper_bounds) else 0 for t in range(T)]
            ax.step(periods, ubs, where="mid", color="red", linestyle="--", linewidth=1.5,
                    label=f"Mining UB ({mc.name})")
        if mc.lower_bounds:
            lbs = [mc.lower_bounds[t] if t < len(mc.lower_bounds) else 0 for t in range(T)]
            ax.step(periods, lbs, where="mid", color="orange", linestyle=":", linewidth=1.5,
                    label=f"Mining LB ({mc.name})")

    ax.set_xlabel("Period", fontsize=11)
    ax.set_ylabel("Tonnage", fontsize=11)
    ax.set_title(f"Mining Profile — {instance.name} | {solution.solver_name}", fontsize=13)
    ax.set_xticks(periods)
    ax.legend(fontsize=9)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[VIZ] Saved → {save_path}")

    return fig


def plot_blocks_per_period(
    solution: Solution,
    block_model: BlockModel,
    n_periods: int,
    figsize: tuple = (13, 5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Stacked bar: number of ore vs. waste blocks extracted per period.
    """
    ore_counts = np.zeros(n_periods, dtype=int)
    waste_counts = np.zeros(n_periods, dtype=int)

    for bid, period_dest in solution.schedule.items():
        for t, dest in period_dest.items():
            if 0 <= t < n_periods:
                if bid in block_model.blocks:
                    if block_model.blocks[bid].is_ore():
                        ore_counts[t] += 1
                    else:
                        waste_counts[t] += 1

    periods = np.arange(1, n_periods + 1)
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(periods, ore_counts, label="Ore Blocks", color="#27ae60", alpha=0.85)
    ax.bar(periods, waste_counts, bottom=ore_counts, label="Waste Blocks", color="#e67e22", alpha=0.85)

    ax.set_xlabel("Period", fontsize=11)
    ax.set_ylabel("Number of Blocks", fontsize=11)
    ax.set_title(f"Blocks Extracted per Period — {solution.solver_name}", fontsize=13)
    ax.set_xticks(periods)
    ax.legend(fontsize=9)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[VIZ] Saved → {save_path}")

    return fig
