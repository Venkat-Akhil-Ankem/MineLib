"""
src/solvers/lp_relaxation.py
─────────────────────────────
LP Relaxation solver for CPIT and PCPSP.

Solves the continuous relaxation (all x ∈ [0,1]) of the MIP formulation.
This provides:
  1. A valid upper bound on the MIP optimal value
  2. Fractional solutions that indicate which blocks are "borderline"
  3. Dual variable information for pricing / column generation (future)

The LP relaxation can be solved much faster than the MIP and gives
useful bounds even for very large instances.
"""

from __future__ import annotations
from src.models.pcpsp_model import PCPSPInstance
from src.solvers.mip_solver import PCPSPMIPSolver
from src.solvers.base_solver import Solution


class LPRelaxationSolver(PCPSPMIPSolver):
    """
    Solves the LP relaxation of PCPSP (all variables continuous in [0,1]).

    Inherits from PCPSPMIPSolver with relax=True.

    The returned solution:
      - objective_value = LP upper bound (≥ true optimal MIP value)
      - status = 'optimal' (LP is always solvable if feasible)
      - extracted_blocks = blocks with x > 0.5 in LP solution (rounded)

    Use this to:
      1. Quickly bound how good a heuristic solution is
      2. Identify the LP gap:  gap = (LP value - heuristic value) / LP value
    """

    def __init__(self, instance: PCPSPInstance, solver_name: str = "CBC"):
        super().__init__(
            instance=instance,
            time_limit=600,
            mip_gap=1e-6,
            solver_name=solver_name,
            relax=True,
        )
        self.name = f"LP-Relaxation-{solver_name}"

    def _solve(self) -> Solution:
        sol = super()._solve()
        sol.solver_name = self.name
        # LP upper bound is stored as objective_value
        sol.upper_bound = sol.objective_value
        return sol
