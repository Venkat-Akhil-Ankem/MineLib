"""
src/utils/metrics.py
─────────────────────
Solution quality metrics for benchmarking and comparison.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.solvers.base_solver import Solution


def optimality_gap(solution: Solution, best_known: Optional[float] = None) -> float:
    """
    Compute relative optimality gap (%).

    If best_known is provided, gap = (best_known - sol) / best_known.
    Otherwise uses solution's own upper bound.
    """
    ref = best_known if best_known is not None else solution.upper_bound
    if ref is None or ref == 0 or ref == float("inf"):
        return float("inf")
    return 100.0 * abs(ref - solution.objective_value) / abs(ref)


def extraction_rate(solution: Solution, n_total_blocks: int) -> float:
    """Fraction of total blocks extracted."""
    return solution.n_extracted / max(n_total_blocks, 1)


def compare_solutions(solutions: List[Solution]) -> Dict:
    """
    Compare multiple solutions on common metrics.

    Returns a dictionary suitable for display / export.
    """
    if not solutions:
        return {}

    best_obj = max(s.objective_value for s in solutions)

    records = []
    for s in solutions:
        gap = (best_obj - s.objective_value) / max(abs(best_obj), 1e-9) * 100
        records.append({
            "solver": s.solver_name,
            "status": s.status,
            "objective": round(s.objective_value, 4),
            "gap_to_best_%": round(gap, 3),
            "n_extracted": s.n_extracted,
            "runtime_s": round(s.runtime_seconds, 3),
        })

    # Sort by objective descending
    records.sort(key=lambda r: r["objective"], reverse=True)
    return {"best_objective": best_obj, "results": records}


def print_comparison_table(solutions: List[Solution]) -> None:
    """Pretty-print a comparison table of solver results."""
    comp = compare_solutions(solutions)
    if not comp:
        print("No solutions to compare.")
        return

    print(f"\n{'Solver':<30} {'Status':<12} {'Objective':>14} {'Gap%':>8} {'Extracted':>10} {'Time(s)':>9}")
    print("─" * 90)
    for r in comp["results"]:
        print(
            f"{r['solver']:<30} {r['status']:<12} {r['objective']:>14,.4f} "
            f"{r['gap_to_best_%']:>8.3f} {r['n_extracted']:>10,} {r['runtime_s']:>9.3f}"
        )
    print("─" * 90)
    print(f"  Best known objective: {comp['best_objective']:,.4f}\n")
