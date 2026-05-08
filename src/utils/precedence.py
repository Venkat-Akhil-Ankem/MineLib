"""
src/utils/precedence.py
────────────────────────
Utilities for working with the precedence graph of a block model.

The precedence graph is a DAG where:
  - Nodes = blocks
  - Arc (u → v) means block u must be extracted before block v

Key operations:
  - Topological sort (extraction order validation)
  - Transitive closure (implied precedences)
  - Reachability queries
  - Slope cone generation for regular grids
"""

from __future__ import annotations

from typing import Dict, Generator, List, Optional, Set, Tuple

import networkx as nx
import numpy as np

from src.models.block_model import BlockModel


def build_precedence_graph(block_model: BlockModel) -> nx.DiGraph:
    """
    Build a NetworkX directed graph representing the precedence constraints.

    Arc (u → v) means block u is a predecessor of block v.
    (i.e., u must be extracted before v)

    Parameters
    ----------
    block_model : BlockModel

    Returns
    -------
    nx.DiGraph
    """
    G = nx.DiGraph()
    G.add_nodes_from(block_model.block_ids)
    for bid, block in block_model.blocks.items():
        for pred_id in block.predecessors:
            G.add_edge(pred_id, bid)  # pred_id must come before bid
    return G


def topological_sort(block_model: BlockModel) -> List[int]:
    """
    Return blocks in a valid extraction order (topological sort).
    Raises ValueError if the precedence graph has a cycle.

    Returns
    -------
    List[int]
        Block IDs in extraction-feasible order.
    """
    G = build_precedence_graph(block_model)
    try:
        return list(nx.topological_sort(G))
    except nx.NetworkXUnfeasible:
        raise ValueError("Precedence graph contains a cycle — instance is infeasible!")


def is_topologically_valid(block_model: BlockModel) -> bool:
    """Return True if the precedence graph is a DAG (no cycles)."""
    G = build_precedence_graph(block_model)
    return nx.is_directed_acyclic_graph(G)


def check_solution_feasibility(
    block_model: BlockModel,
    extracted_blocks: List[int],
) -> Tuple[bool, List[Tuple[int, int]]]:
    """
    Verify that an extracted set satisfies all precedence constraints.

    Parameters
    ----------
    block_model : BlockModel
    extracted_blocks : List[int]
        Block IDs in the proposed pit.

    Returns
    -------
    (is_feasible, violated_arcs)
        violated_arcs is a list of (block_id, predecessor_id) pairs that
        are violated (predecessor not in pit).
    """
    pit_set = set(extracted_blocks)
    violations = []
    for bid in extracted_blocks:
        for pred_id in block_model.blocks[bid].predecessors:
            if pred_id not in pit_set:
                violations.append((bid, pred_id))
    return len(violations) == 0, violations


def check_schedule_feasibility(
    block_model: BlockModel,
    schedule: Dict[int, Dict[int, str]],
) -> Tuple[bool, List[Tuple[int, int, int, int]]]:
    """
    Verify that a PCPSP schedule satisfies temporal precedence constraints.
    Block u must be scheduled in period t_u ≤ t_v for all v where u is a
    predecessor of v.

    Returns
    -------
    (is_feasible, violations)
        violations: list of (block_v, pred_u, t_v, t_u) tuples where t_u > t_v
    """
    # Build period map: block_id → earliest scheduled period
    period_of: Dict[int, int] = {}
    for bid, pd in schedule.items():
        if pd:
            period_of[bid] = min(pd.keys())

    violations = []
    for bid in schedule:
        if bid not in period_of:
            continue
        t_v = period_of[bid]
        for pred_id in block_model.blocks[bid].predecessors:
            if pred_id in period_of:
                t_u = period_of[pred_id]
                if t_u > t_v:
                    violations.append((bid, pred_id, t_v, t_u))
            # If predecessor is not scheduled at all — that is also a violation
            # for strict feasibility, but MineLib allows partial schedules
    return len(violations) == 0, violations


def generate_slope_precedences(
    nx_: int,
    ny_: int,
    nz_: int,
    slope_w: int = 1,
) -> List[Tuple[int, int]]:
    """
    Generate slope (cone) precedences for a regular 3D grid.

    For each block at bench z, all blocks within a horizontal radius of
    `slope_w` blocks at bench z-1 must be extracted first.

    Parameters
    ----------
    nx_, ny_, nz_ : int
        Grid dimensions.
    slope_w : int
        Slope width in blocks (1 = 45° slope for unit blocks).

    Returns
    -------
    List[Tuple[int, int]]
        List of (predecessor_id, block_id) pairs.
        block_id must be extracted after predecessor_id.
    """
    def coord_to_id(x, y, z):
        return z * nx_ * ny_ + y * nx_ + x

    precedences = []
    for z in range(1, nz_):
        for y in range(ny_):
            for x in range(nx_):
                bid = coord_to_id(x, y, z)
                for dx in range(-slope_w, slope_w + 1):
                    for dy in range(-slope_w, slope_w + 1):
                        px, py = x + dx, y + dy
                        if 0 <= px < nx_ and 0 <= py < ny_:
                            pred_id = coord_to_id(px, py, z - 1)
                            precedences.append((pred_id, bid))

    return precedences


def predecessors_closure(
    block_model: BlockModel,
    block_id: int,
) -> Set[int]:
    """
    Return the set of all blocks that must be extracted before `block_id`
    (transitive closure of predecessors).
    """
    G = build_precedence_graph(block_model)
    return nx.ancestors(G, block_id)


def successors_closure(
    block_model: BlockModel,
    block_id: int,
) -> Set[int]:
    """
    Return the set of all blocks that require `block_id` to be extracted first
    (transitive closure of successors).
    """
    G = build_precedence_graph(block_model)
    return nx.descendants(G, block_id)


def longest_path_to_surface(block_model: BlockModel) -> Dict[int, int]:
    """
    Compute the longest path (in number of edges) from each block to any
    source node (block with no predecessors, i.e., surface block).
    This gives a lower bound on the earliest period a block can be extracted.

    Returns
    -------
    Dict[int, int]
        block_id → minimum number of preceding blocks in the longest chain.
    """
    G = build_precedence_graph(block_model)
    depths = {}
    for node in nx.topological_sort(G):
        preds = list(G.predecessors(node))
        if not preds:
            depths[node] = 0
        else:
            depths[node] = 1 + max(depths.get(p, 0) for p in preds)
    return depths
