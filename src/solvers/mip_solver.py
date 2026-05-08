"""
src/solvers/mip_solver.py
─────────────────────────
Mixed-Integer Programming solver for CPIT and PCPSP using PuLP.

This solver formulates the exact MIP model and solves it with the
available backend (CBC by default; Gurobi/CPLEX if installed).

For large instances, the MIP will be too slow — use heuristics instead.
This solver is intended for:
  - Small/medium instances (< 5,000 blocks)
  - Computing LP relaxation upper bounds for larger instances
  - Validating heuristic solutions
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.models.block_model import BlockModel
from src.models.pcpsp_model import PCPSPInstance
from src.solvers.base_solver import BaseSolver, Solution


# ─────────────────────────────────────────────────────────────────────────────
# PCPSP MIP Solver
# ─────────────────────────────────────────────────────────────────────────────

class PCPSPMIPSolver(BaseSolver):
    """
    Exact MIP solver for the Precedence-Constrained Production Scheduling Problem.

    Formulation
    -----------
    Variables:  x[b, d, t] ∈ {0,1}  =  1 if block b is sent to destination d in period t

    Objective:  maximize  Σ_{b,d,t}  v_{b,d} / (1+r)^t  ·  x[b,d,t]

    Constraints:
      (1) Precedence:    Σ_{τ≤t, d} x[p,d,τ]  ≥  Σ_{τ≤t, d} x[b,d,τ]
                         for all (b, p) in Pred(b), all t
      (2) Extract once:  Σ_{t,d} x[b,d,t]  ≤  1          for all b
      (3) Mining UB:     Σ_b Σ_d  w_b · x[b,d,t]  ≤  U^mine_t   for all t
      (4) Mining LB:     Σ_b Σ_d  w_b · x[b,d,t]  ≥  L^mine_t   for all t
      (5) Processing UB: Σ_b  w^ore_b · x[b,mill,t]  ≤  U^proc_t  for all t

    Parameters
    ----------
    instance : PCPSPInstance
    time_limit : int
        Solver time limit in seconds.
    mip_gap : float
        Relative MIP optimality gap tolerance (e.g., 0.01 = 1%).
    solver_name : str
        PuLP solver name: 'CBC' | 'GUROBI' | 'CPLEX_PY' | 'GLPK'
    relax : bool
        If True, solve LP relaxation (all variables continuous in [0,1]).
    """

    def __init__(
        self,
        instance: PCPSPInstance,
        time_limit: int = 3600,
        mip_gap: float = 0.01,
        solver_name: str = "CBC",
        relax: bool = False,
    ):
        super().__init__(name=f"PCPSP-{'LP' if relax else 'MIP'}-{solver_name}")
        self.instance = instance
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.solver_name = solver_name
        self.relax = relax

    def _solve(self) -> Solution:
        try:
            import pulp
        except ImportError:
            raise ImportError("PuLP is required: pip install pulp")

        inst = self.instance
        bm: BlockModel = inst.block_model
        T = list(range(inst.n_periods))
        D = inst.destinations
        B = list(bm.blocks.keys())
        discount = inst.discount_factors

        # ── Variable type ──────────────────────────────────────────────────────
        cat = "Continuous" if self.relax else "Binary"

        # ── Create LP/MIP problem ──────────────────────────────────────────────
        prob = pulp.LpProblem(f"PCPSP_{inst.name}", pulp.LpMaximize)

        # ── Decision variables x[b, d, t] ──────────────────────────────────────
        x = pulp.LpVariable.dicts(
            "x",
            [(b, d, t) for b in B for d in D for t in T],
            lowBound=0,
            upBound=1,
            cat=cat,
        )

        # ── Objective: maximize discounted NPV ─────────────────────────────────
        prob += pulp.lpSum(
            inst.block_values_by_dest.get(d, {}).get(b, 0.0) * discount[t] * x[(b, d, t)]
            for b in B for d in D for t in T
        ), "NPV"

        # ── Constraint (2): each block extracted at most once ──────────────────
        for b in B:
            prob += (
                pulp.lpSum(x[(b, d, t)] for d in D for t in T) <= 1,
                f"extract_once_{b}",
            )

        # ── Constraint (1): precedence ─────────────────────────────────────────
        for b in B:
            for pred_id in bm.blocks[b].predecessors:
                if pred_id in bm.blocks:
                    for t in T:
                        prob += (
                            pulp.lpSum(x[(pred_id, d, tau)] for d in D for tau in range(t + 1))
                            >= pulp.lpSum(x[(b, d, tau)] for d in D for tau in range(t + 1)),
                            f"prec_{b}_{pred_id}_{t}",
                        )

        # ── Constraint (3,4): mining capacity ─────────────────────────────────
        for mc in inst.mining_constraints:
            for t in T:
                mining_expr = pulp.lpSum(
                    bm.blocks[b].tonnage * x[(b, d, t)]
                    for b in B for d in D
                )
                if mc.upper_bounds[t] > 0:
                    prob += (mining_expr <= mc.upper_bounds[t], f"mine_ub_{t}")
                if mc.lower_bounds[t] > 0:
                    prob += (mining_expr >= mc.lower_bounds[t], f"mine_lb_{t}")

        # ── Constraint (5): processing capacity ────────────────────────────────
        mill_dest = D[0] if D else "dest_0"
        for pc in inst.processing_constraints:
            for t in T:
                proc_expr = pulp.lpSum(
                    bm.blocks[b].ore_tonnage * x[(b, mill_dest, t)]
                    for b in B
                )
                if pc.upper_bounds[t] > 0:
                    prob += (proc_expr <= pc.upper_bounds[t], f"proc_ub_{t}")
                if pc.lower_bounds[t] > 0:
                    prob += (proc_expr >= pc.lower_bounds[t], f"proc_lb_{t}")

        # ── Solve ──────────────────────────────────────────────────────────────
        solver = self._get_solver(pulp)
        prob.solve(solver)

        # ── Extract solution ───────────────────────────────────────────────────
        status_map = {
            1: "optimal", 0: "infeasible", -1: "infeasible",
            -2: "timeout", -3: "error",
        }
        status = status_map.get(pulp.LpStatus.index(pulp.LpStatus[prob.status]), "unknown") \
            if hasattr(pulp, "LpStatus") else "feasible"

        obj = pulp.value(prob.objective) or 0.0

        # Build schedule
        extracted = []
        schedule: Dict[int, Dict[int, str]] = {}
        for b in B:
            for d in D:
                for t in T:
                    val = pulp.value(x[(b, d, t)])
                    if val is not None and val > 0.5:
                        extracted.append(b)
                        if b not in schedule:
                            schedule[b] = {}
                        schedule[b][t] = d

        return Solution(
            status=status,
            objective_value=float(obj),
            extracted_blocks=list(set(extracted)),
            schedule=schedule,
            metadata={
                "n_variables": len(x),
                "n_constraints": len(prob.constraints),
                "solver_backend": self.solver_name,
                "relaxed": self.relax,
            },
        )

    def _get_solver(self, pulp):
        """Return the appropriate PuLP solver."""
        opts = {
            "CBC": pulp.PULP_CBC_CMD(
                timeLimit=self.time_limit,
                gapRel=self.mip_gap,
                msg=0,
            ),
        }
        try:
            if self.solver_name == "GUROBI":
                return pulp.GUROBI(timeLimit=self.time_limit, MIPGap=self.mip_gap, msg=0)
            elif self.solver_name == "CPLEX":
                return pulp.CPLEX_PY(timelimit=self.time_limit, mip_gap=self.mip_gap, msg=0)
        except Exception:
            pass
        return opts.get(self.solver_name, opts["CBC"])
