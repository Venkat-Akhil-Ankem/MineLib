"""
src/solvers/heuristics/sliding_window.py
─────────────────────────────────────────
Sliding Window Heuristic for PCPSP.

Algorithm
---------
Instead of solving the full multi-period MIP at once (which is intractable
for large instances), we solve a sequence of smaller MIPs, each covering a
"window" of W consecutive periods.

  Step 1: Fix periods already scheduled (before window start).
  Step 2: Solve MIP over the current window of W periods.
  Step 3: Commit the first period's solution; slide the window by 1.
  Step 4: Repeat until all periods are covered.

This gives much better solutions than the pure greedy, while remaining
tractable for medium-large instances.

Reference: Boland et al. (2009), Chicoisne et al. (2012).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set

import numpy as np

from src.models.block_model import BlockModel
from src.models.pcpsp_model import PCPSPInstance
from src.solvers.base_solver import BaseSolver, Solution


class SlidingWindowSolver(BaseSolver):
    """
    Sliding Window heuristic for PCPSP.

    Parameters
    ----------
    instance : PCPSPInstance
    window_size : int
        Number of periods in each sub-MIP window (W). Larger = better quality
        but slower. Typical values: 3–7.
    time_limit_per_window : int
        Time limit (seconds) for each sub-MIP.
    mip_gap : float
        MIP gap for each sub-MIP.
    solver_backend : str
        'CBC' | 'GUROBI' | 'CPLEX'
    fallback_to_greedy : bool
        If a window MIP fails, fall back to greedy for that window.
    """

    def __init__(
        self,
        instance: PCPSPInstance,
        window_size: int = 5,
        time_limit_per_window: int = 120,
        mip_gap: float = 0.02,
        solver_backend: str = "CBC",
        fallback_to_greedy: bool = True,
    ):
        super().__init__(name=f"SlidingWindow-W{window_size}")
        self.instance = instance
        self.window_size = window_size
        self.time_limit_per_window = time_limit_per_window
        self.mip_gap = mip_gap
        self.solver_backend = solver_backend
        self.fallback_to_greedy = fallback_to_greedy

    def _solve(self) -> Solution:
        inst = self.instance
        bm: BlockModel = inst.block_model
        T = inst.n_periods
        W = self.window_size

        extracted: Set[int] = set()
        schedule: Dict[int, Dict[int, str]] = {}
        total_npv = 0.0

        # Track which blocks became available (all predecessors extracted)
        predecessor_remaining: Dict[int, int] = {
            bid: len(bm.blocks[bid].predecessors) for bid in bm.blocks
        }
        successors: Dict[int, List[int]] = {bid: [] for bid in bm.blocks}
        for bid, block in bm.blocks.items():
            for pred_id in block.predecessors:
                if pred_id in successors:
                    successors[pred_id].append(bid)

        # Slide window across all periods
        for t_start in range(T):
            t_end = min(t_start + W, T)
            window_periods = list(range(t_start, t_end))

            # Solve sub-MIP for this window
            window_schedule, window_npv = self._solve_window(
                inst, bm, window_periods, extracted, predecessor_remaining
            )

            # Commit only period t_start (first period of window)
            committed_blocks = []
            for bid, period_dest in window_schedule.items():
                if t_start in period_dest:
                    dest = period_dest[t_start]
                    if bid not in extracted:
                        extracted.add(bid)
                        committed_blocks.append(bid)
                        if bid not in schedule:
                            schedule[bid] = {}
                        schedule[bid][t_start] = dest
                        val = inst.block_values_by_dest.get(dest, {}).get(bid, bm.blocks[bid].value)
                        total_npv += val * inst.discount_factors[t_start]

            # Update availability
            for bid in committed_blocks:
                for succ_id in successors[bid]:
                    predecessor_remaining[succ_id] -= 1

        return Solution(
            status="feasible",
            objective_value=total_npv,
            extracted_blocks=list(extracted),
            schedule=schedule,
            metadata={
                "window_size": W,
                "n_periods": T,
                "blocks_scheduled": len(extracted),
                "solver_backend": self.solver_backend,
            },
        )

    def _solve_window(
        self,
        inst: PCPSPInstance,
        bm: BlockModel,
        window_periods: List[int],
        already_extracted: Set[int],
        predecessor_remaining: Dict[int, int],
    ) -> tuple:
        """
        Solve a sub-MIP for a window of periods.
        Returns (schedule_dict, npv_value).
        """
        try:
            import pulp
        except ImportError:
            return self._greedy_window(inst, bm, window_periods, already_extracted, predecessor_remaining)

        # Candidate blocks: not yet extracted, all predecessors done
        candidates = [
            bid for bid in bm.blocks
            if bid not in already_extracted and predecessor_remaining.get(bid, 1) == 0
        ]

        if not candidates:
            return {}, 0.0

        D = inst.destinations
        T_win = window_periods
        disc = inst.discount_factors

        prob = pulp.LpProblem(f"Window_{window_periods[0]}", pulp.LpMaximize)

        x = pulp.LpVariable.dicts(
            "x",
            [(b, d, t) for b in candidates for d in D for t in T_win],
            lowBound=0, upBound=1, cat="Binary",
        )

        # Objective: NPV over window
        prob += pulp.lpSum(
            inst.block_values_by_dest.get(d, {}).get(b, 0.0) * disc[t] * x[(b, d, t)]
            for b in candidates for d in D for t in T_win
        )

        # Each block at most once in the window
        for b in candidates:
            prob += pulp.lpSum(x[(b, d, t)] for d in D for t in T_win) <= 1

        # Precedence within window
        for b in candidates:
            for pred_id in bm.blocks[b].predecessors:
                if pred_id in candidates:
                    for ti, t in enumerate(T_win):
                        prob += (
                            pulp.lpSum(x[(pred_id, d, tau)] for d in D for tau in T_win[:ti+1])
                            >= pulp.lpSum(x[(b, d, tau)] for d in D for tau in T_win[:ti+1]),
                        )

        # Mining / processing constraints
        for mc in inst.mining_constraints:
            for t in T_win:
                if t < len(mc.upper_bounds) and mc.upper_bounds[t] > 0:
                    prob += (
                        pulp.lpSum(bm.blocks[b].tonnage * x[(b, d, t)] for b in candidates for d in D)
                        <= mc.upper_bounds[t]
                    )

        mill_dest = D[0]
        for pc in inst.processing_constraints:
            for t in T_win:
                if t < len(pc.upper_bounds) and pc.upper_bounds[t] > 0:
                    prob += (
                        pulp.lpSum(bm.blocks[b].ore_tonnage * x[(b, mill_dest, t)] for b in candidates)
                        <= pc.upper_bounds[t]
                    )

        solver = pulp.PULP_CBC_CMD(
            timeLimit=self.time_limit_per_window,
            gapRel=self.mip_gap,
            msg=0,
        )
        prob.solve(solver)

        # Extract window schedule
        window_schedule: Dict[int, Dict[int, str]] = {}
        npv = pulp.value(prob.objective) or 0.0

        for b in candidates:
            for d in D:
                for t in T_win:
                    val = pulp.value(x[(b, d, t)])
                    if val is not None and val > 0.5:
                        if b not in window_schedule:
                            window_schedule[b] = {}
                        window_schedule[b][t] = d

        return window_schedule, float(npv)

    def _greedy_window(self, inst, bm, window_periods, already_extracted, predecessor_remaining):
        """Fallback greedy for a single window."""
        schedule = {}
        npv = 0.0
        available = [
            bid for bid in bm.blocks
            if bid not in already_extracted and predecessor_remaining.get(bid, 1) == 0
        ]
        mill = inst.destinations[0] if inst.destinations else "dest_0"
        for t in window_periods:
            disc = inst.discount_factors[t]
            for bid in sorted(available, key=lambda b: -bm.blocks[b].value):
                if bid not in schedule:
                    schedule[bid] = {}
                schedule[bid][t] = mill
                val = inst.block_values_by_dest.get(mill, {}).get(bid, bm.blocks[bid].value)
                npv += val * disc
                break  # greedy: one block per period in fallback
        return schedule, npv
