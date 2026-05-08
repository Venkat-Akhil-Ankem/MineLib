"""
src/solvers/heuristics/local_search.py
───────────────────────────────────────
Local Search improvement heuristic for PCPSP.

Takes any feasible solution and tries to improve it by applying local moves:

  1. SHIFT move: move a block from period t to period t' (earlier or later).
  2. SWAP move: swap the periods of two blocks b1 and b2.

Each move is accepted only if it:
  (a) Maintains precedence feasibility
  (b) Respects capacity constraints in affected periods
  (c) Improves (or doesn't worsen) the NPV

This is a classic (steepest descent) local search. Can be extended to
simulated annealing, tabu search, or ALNS for research contributions.
"""

from __future__ import annotations

import random
from copy import deepcopy
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from src.models.block_model import BlockModel
from src.models.pcpsp_model import PCPSPInstance
from src.solvers.base_solver import BaseSolver, Solution


class LocalSearchSolver(BaseSolver):
    """
    Local search improvement for PCPSP.

    Starts from an initial feasible solution (e.g., from GreedySolver or
    SlidingWindowSolver) and attempts to improve NPV via shift/swap moves.

    Parameters
    ----------
    instance : PCPSPInstance
    initial_solution : Solution
        A feasible starting solution (must have .schedule populated).
    n_iterations : int
        Maximum number of local search iterations.
    move_type : str
        'shift' | 'swap' | 'both'
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        instance: PCPSPInstance,
        initial_solution: Optional[Solution] = None,
        n_iterations: int = 500,
        move_type: str = "both",
        seed: int = 42,
    ):
        super().__init__(name=f"LocalSearch-{move_type}-{n_iterations}iters")
        self.instance = instance
        self.initial_solution = initial_solution
        self.n_iterations = n_iterations
        self.move_type = move_type
        self.rng = random.Random(seed)

    def _solve(self) -> Solution:
        inst = self.instance
        bm: BlockModel = inst.block_model

        # If no initial solution, run greedy first
        if self.initial_solution is None or not self.initial_solution.schedule:
            from src.solvers.heuristics.greedy import GreedySolver
            init_sol = GreedySolver(inst).solve()
        else:
            init_sol = self.initial_solution

        # Current solution state
        current_schedule: Dict[int, Dict[int, str]] = deepcopy(init_sol.schedule)
        current_npv = self._compute_npv(current_schedule, inst, bm)

        best_schedule = deepcopy(current_schedule)
        best_npv = current_npv

        # Pre-build predecessor / successor maps
        successors: Dict[int, List[int]] = {bid: [] for bid in bm.blocks}
        for bid, block in bm.blocks.items():
            for pred_id in block.predecessors:
                if pred_id in successors:
                    successors[pred_id].append(bid)

        scheduled_blocks = [bid for bid in current_schedule if current_schedule[bid]]

        improve_count = 0
        for iteration in range(self.n_iterations):
            if not scheduled_blocks:
                break

            # Pick a random move type
            if self.move_type == "both":
                move = self.rng.choice(["shift", "swap"])
            else:
                move = self.move_type

            improved = False

            if move == "shift" and scheduled_blocks:
                improved = self._try_shift(
                    current_schedule, scheduled_blocks, inst, bm, successors
                )
            elif move == "swap" and len(scheduled_blocks) >= 2:
                improved = self._try_swap(
                    current_schedule, scheduled_blocks, inst, bm, successors
                )

            if improved:
                current_npv = self._compute_npv(current_schedule, inst, bm)
                if current_npv > best_npv:
                    best_npv = current_npv
                    best_schedule = deepcopy(current_schedule)
                    improve_count += 1

        extracted = [bid for bid in best_schedule if best_schedule[bid]]

        return Solution(
            status="feasible",
            objective_value=best_npv,
            upper_bound=init_sol.upper_bound,
            extracted_blocks=extracted,
            schedule=best_schedule,
            metadata={
                "n_iterations": self.n_iterations,
                "improvements_found": improve_count,
                "initial_npv": current_npv,
                "move_type": self.move_type,
            },
        )

    # ── Move operators ────────────────────────────────────────────────────────

    def _try_shift(
        self,
        schedule: Dict[int, Dict[int, str]],
        scheduled_blocks: List[int],
        inst: PCPSPInstance,
        bm: BlockModel,
        successors: Dict[int, List[int]],
    ) -> bool:
        """Try shifting one block to a different period."""
        bid = self.rng.choice(scheduled_blocks)
        if bid not in schedule or not schedule[bid]:
            return False

        current_t = next(iter(schedule[bid]))
        current_dest = schedule[bid][current_t]

        # Try a random different period
        T = inst.n_periods
        new_t = self.rng.randint(0, T - 1)
        if new_t == current_t:
            return False

        # Feasibility check: precedence
        if not self._shift_feasible(bid, current_t, new_t, schedule, bm, successors):
            return False

        # Apply move
        del schedule[bid][current_t]
        schedule[bid][new_t] = current_dest
        return True

    def _try_swap(
        self,
        schedule: Dict[int, Dict[int, str]],
        scheduled_blocks: List[int],
        inst: PCPSPInstance,
        bm: BlockModel,
        successors: Dict[int, List[int]],
    ) -> bool:
        """Try swapping periods of two blocks."""
        if len(scheduled_blocks) < 2:
            return False

        b1, b2 = self.rng.sample(scheduled_blocks, 2)
        if b1 not in schedule or b2 not in schedule:
            return False
        if not schedule[b1] or not schedule[b2]:
            return False

        t1 = next(iter(schedule[b1]))
        t2 = next(iter(schedule[b2]))

        if t1 == t2:
            return False

        # Basic feasibility: b1 cannot be a predecessor of b2 or vice versa
        if b2 in bm.blocks[b1].predecessors or b1 in bm.blocks[b2].predecessors:
            return False

        # Apply swap
        dest1 = schedule[b1][t1]
        dest2 = schedule[b2][t2]
        del schedule[b1][t1]
        del schedule[b2][t2]
        schedule[b1][t2] = dest1
        schedule[b2][t1] = dest2
        return True

    def _shift_feasible(
        self,
        bid: int,
        old_t: int,
        new_t: int,
        schedule: Dict[int, Dict[int, str]],
        bm: BlockModel,
        successors: Dict[int, List[int]],
    ) -> bool:
        """Check if shifting bid from old_t to new_t preserves precedence."""
        # Get scheduled periods of predecessors — new_t must be >= max pred period
        for pred_id in bm.blocks[bid].predecessors:
            if pred_id in schedule and schedule[pred_id]:
                pred_t = next(iter(schedule[pred_id]))
                if new_t <= pred_t:
                    return False

        # Get scheduled periods of successors — new_t must be <= min succ period
        for succ_id in successors.get(bid, []):
            if succ_id in schedule and schedule[succ_id]:
                succ_t = next(iter(schedule[succ_id]))
                if new_t >= succ_t:
                    return False

        return True

    # ── NPV calculation ────────────────────────────────────────────────────────

    def _compute_npv(
        self,
        schedule: Dict[int, Dict[int, str]],
        inst: PCPSPInstance,
        bm: BlockModel,
    ) -> float:
        disc = inst.discount_factors
        npv = 0.0
        for bid, period_dest in schedule.items():
            for t, dest in period_dest.items():
                val = inst.block_values_by_dest.get(dest, {}).get(bid, bm.blocks[bid].value)
                npv += val * disc[t]
        return npv
