"""
src/solvers/heuristics/greedy.py
─────────────────────────────────
Greedy heuristic for PCPSP.

Strategy:
  At each period, extract the set of "available" blocks (all predecessors
  already extracted) with the highest discounted NPV per tonne, subject to
  the mining and processing capacity constraints.

This is fast and gives a feasible starting solution. The quality depends
heavily on the tie-breaking rule and value metric used.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set

import numpy as np

from src.models.block_model import BlockModel
from src.models.pcpsp_model import PCPSPInstance
from src.solvers.base_solver import BaseSolver, Solution


class GreedySolver(BaseSolver):
    """
    Period-by-period greedy scheduler for PCPSP.

    Parameters
    ----------
    instance : PCPSPInstance
    priority : str
        Block priority metric: 'npv_per_tonne' | 'npv' | 'grade'
    """

    def __init__(self, instance: PCPSPInstance, priority: str = "npv_per_tonne"):
        super().__init__(name=f"Greedy-{priority}")
        self.instance = instance
        self.priority = priority

    def _solve(self) -> Solution:
        inst = self.instance
        bm: BlockModel = inst.block_model
        T = inst.n_periods
        discount = inst.discount_factors
        mill_dest = inst.destinations[0] if inst.destinations else "dest_0"
        dump_dest = inst.destinations[1] if len(inst.destinations) > 1 else mill_dest

        extracted: Set[int] = set()
        schedule: Dict[int, Dict[int, str]] = {}
        total_npv = 0.0

        # Pre-compute successor counts for availability tracking
        predecessor_count: Dict[int, int] = {bid: len(bm.blocks[bid].predecessors) for bid in bm.blocks}
        successors: Dict[int, List[int]] = {bid: [] for bid in bm.blocks}
        for bid, block in bm.blocks.items():
            for pred_id in block.predecessors:
                if pred_id in successors:
                    successors[pred_id].append(bid)

        # Available = blocks with all predecessors extracted
        available: Set[int] = {
            bid for bid, count in predecessor_count.items() if count == 0
        }

        for t in range(T):
            disc = discount[t]

            # Get mining / processing limits for period t
            mine_limit = float("inf")
            proc_limit = float("inf")

            for mc in inst.mining_constraints:
                if t < len(mc.upper_bounds) and mc.upper_bounds[t] > 0:
                    mine_limit = min(mine_limit, mc.upper_bounds[t])
            for pc in inst.processing_constraints:
                if t < len(pc.upper_bounds) and pc.upper_bounds[t] > 0:
                    proc_limit = min(proc_limit, pc.upper_bounds[t])

            mine_used = 0.0
            proc_used = 0.0

            # Score available blocks
            scored = self._score_blocks(list(available), bm, inst, disc, mill_dest)

            # Greedily select blocks within capacity
            period_extracted = []
            for bid, score, dest in scored:
                block = bm.blocks[bid]
                # Check mining capacity
                if mine_used + block.tonnage > mine_limit + 1e-6:
                    continue
                # Check processing capacity
                if dest == mill_dest:
                    if proc_used + block.ore_tonnage > proc_limit + 1e-6:
                        # Try sending to dump instead
                        dest = dump_dest

                mine_used += block.tonnage
                if dest == mill_dest:
                    proc_used += block.ore_tonnage

                # Assign block to this period
                period_extracted.append(bid)
                val = inst.block_values_by_dest.get(dest, {}).get(bid, block.value)
                total_npv += val * disc

                if bid not in schedule:
                    schedule[bid] = {}
                schedule[bid][t] = dest

            # Update availability
            for bid in period_extracted:
                available.discard(bid)
                extracted.add(bid)
                for succ_id in successors[bid]:
                    predecessor_count[succ_id] -= 1
                    if predecessor_count[succ_id] == 0:
                        available.add(succ_id)

        return Solution(
            status="feasible",
            objective_value=total_npv,
            extracted_blocks=list(extracted),
            schedule=schedule,
            metadata={
                "priority_metric": self.priority,
                "n_periods": T,
                "blocks_scheduled": len(extracted),
                "blocks_unscheduled": bm.n_blocks - len(extracted),
            },
        )

    def _score_blocks(
        self,
        block_ids: List[int],
        bm: BlockModel,
        inst: PCPSPInstance,
        discount_factor: float,
        mill_dest: str,
    ) -> List[tuple]:
        """
        Score and sort available blocks by the chosen priority metric.
        Returns list of (block_id, score, destination) sorted descending.
        """
        scored = []
        for bid in block_ids:
            block = bm.blocks[bid]
            mill_val = inst.block_values_by_dest.get(mill_dest, {}).get(bid, block.value)
            npv = mill_val * discount_factor
            tonne = max(block.tonnage, 1.0)

            if self.priority == "npv_per_tonne":
                score = npv / tonne
            elif self.priority == "npv":
                score = npv
            elif self.priority == "grade":
                score = block.grade
            else:
                score = npv / tonne

            dest = mill_dest if mill_val >= 0 else (
                inst.destinations[1] if len(inst.destinations) > 1 else mill_dest
            )
            scored.append((bid, score, dest))

        # Sort descending by score (best blocks first)
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored
