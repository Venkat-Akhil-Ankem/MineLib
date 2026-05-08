"""
src/solvers/upit_maxflow.py
───────────────────────────
Exact solver for the Ultimate Pit Limit Problem (UPIT) via max-flow / min-cut.

Theory
------
UPIT is equivalent to a closure problem on a directed graph, which in turn
can be solved as a minimum s-t cut (= maximum flow) on an auxiliary network.

Construction of the auxiliary flow network:
  - Source node  s
  - Sink node    t
  - For each block b with value v_b > 0:
      Add arc  s → b  with capacity  v_b   (positive value blocks)
  - For each block b with value v_b < 0:
      Add arc  b → t  with capacity  |v_b| (negative value blocks)
  - For each precedence arc  (b must come before b'):
      Add arc  b' → b  with capacity  ∞

Optimal pit = {blocks reachable from s in the residual graph after max-flow}.

References
----------
Picard (1976); Hochbaum & Chen (2000); Chandran & Hochbaum (2009).

This implementation uses NetworkX for clarity and accessibility.
For production-scale instances, replace with a dedicated max-flow library
(e.g., PyMaxflow, OR-Tools, or the C++ MineFlow library).
"""

from __future__ import annotations

from typing import Dict, List, Set

import networkx as nx
import numpy as np

from src.models.block_model import BlockModel
from src.models.upit_model import UPITInstance
from src.solvers.base_solver import BaseSolver, Solution


# Large capacity representing "infinity" for precedence arcs
_INF_CAP = 1e15


class UPITMaxFlowSolver(BaseSolver):
    """
    Exact UPIT solver using the maximum-flow / closure algorithm.

    Parameters
    ----------
    instance : UPITInstance
        The problem instance to solve.
    scale_factor : float
        Capacities must be integer for many max-flow algorithms.
        Block values are multiplied by this factor and rounded.
        Default 1e4 (4 decimal places of precision).

    Example
    -------
    >>> solver = UPITMaxFlowSolver(instance)
    >>> sol = solver.solve()
    >>> sol.print_summary()
    """

    def __init__(self, instance: UPITInstance, scale_factor: float = 1e4):
        super().__init__(name="UPIT-MaxFlow")
        self.instance = instance
        self.scale_factor = scale_factor

    def _solve(self) -> Solution:
        bm: BlockModel = self.instance.block_model

        # ── Build auxiliary flow network ──────────────────────────────────────
        G = nx.DiGraph()
        S = "source"
        T = "sink"
        G.add_node(S)
        G.add_node(T)

        total_positive_value = 0.0

        for bid, block in bm.blocks.items():
            G.add_node(bid)
            v = block.value
            if v > 0:
                # s → block with capacity = block value
                cap = int(round(v * self.scale_factor))
                G.add_edge(S, bid, capacity=cap)
                total_positive_value += v
            elif v < 0:
                # block → t with capacity = |block value|
                cap = int(round(abs(v) * self.scale_factor))
                G.add_edge(bid, T, capacity=cap)

        # Add precedence arcs (predecessor → block, capacity = ∞)
        for bid, block in bm.blocks.items():
            for pred_id in block.predecessors:
                # block requires pred to be extracted first
                # → if block is in pit, pred must be too
                # → arc: pred_id ← bid  (from block to its predecessor)
                # Classical closure encoding: bid → pred_id with ∞ capacity
                G.add_edge(bid, pred_id, capacity=int(_INF_CAP))

        # ── Run max-flow (Dinics / push-relabel via NetworkX) ─────────────────
        try:
            flow_value, flow_dict = nx.maximum_flow(G, S, T, capacity="capacity")
        except nx.NetworkXError as e:
            raise RuntimeError(f"Max-flow failed: {e}")

        # ── Find min-cut (blocks reachable from s in residual graph) ──────────
        # Build residual graph
        residual = nx.DiGraph()
        for u, v, data in G.edges(data=True):
            cap = data["capacity"]
            sent = flow_dict.get(u, {}).get(v, 0)
            residual_cap = cap - sent
            if residual_cap > 0:
                residual.add_edge(u, v)
            # Back edge
            if sent > 0:
                residual.add_edge(v, u)

        # Blocks reachable from source in residual graph = blocks IN the pit
        reachable: Set = nx.descendants(residual, S)
        reachable.add(S)
        pit_blocks = [node for node in reachable if isinstance(node, int)]

        # ── Compute true objective value ───────────────────────────────────────
        objective = sum(bm.blocks[bid].value for bid in pit_blocks)

        # ── Verify feasibility (precedence check) ─────────────────────────────
        pit_set = set(pit_blocks)
        feasible = True
        for bid in pit_blocks:
            for pred_id in bm.blocks[bid].predecessors:
                if pred_id not in pit_set:
                    feasible = False
                    break
            if not feasible:
                break

        return Solution(
            status="optimal" if feasible else "feasible",
            objective_value=objective,
            upper_bound=objective,  # UPIT LP is exact (TU matrix)
            optimality_gap=0.0,
            extracted_blocks=pit_blocks,
            metadata={
                "total_positive_value": total_positive_value,
                "n_pit_blocks": len(pit_blocks),
                "fraction_extracted": len(pit_blocks) / bm.n_blocks,
                "flow_value": flow_value / self.scale_factor,
                "feasibility_verified": feasible,
            },
        )
