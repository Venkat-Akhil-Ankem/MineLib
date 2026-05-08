"""
src/solvers/base_solver.py
──────────────────────────
Abstract base class for all solvers in this framework.
Every solver must implement `solve()` and return a `Solution` object.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Solution dataclass  — returned by every solver
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Solution:
    """
    Unified solution container for UPIT, CPIT, and PCPSP problems.

    Attributes
    ----------
    status : str
        Solver status: 'optimal' | 'feasible' | 'infeasible' | 'timeout' | 'error'
    objective_value : float
        Best objective value found (undiscounted value for UPIT, NPV for PCPSP).
    upper_bound : float
        LP relaxation upper bound (if computed).
    optimality_gap : float
        (upper_bound - objective_value) / upper_bound  (0.0 = proven optimal).
    runtime_seconds : float
        Wall-clock time taken by the solver.
    extracted_blocks : List[int]
        Block IDs that are extracted (UPIT / CPIT).
    schedule : Dict[int, Dict[int, str]]
        For PCPSP: schedule[block_id][period] = destination.
    solver_name : str
        Name of the solver used.
    metadata : Dict
        Any additional solver-specific data.
    """
    status: str = "unknown"
    objective_value: float = 0.0
    upper_bound: float = float("inf")
    optimality_gap: float = float("inf")
    runtime_seconds: float = 0.0
    extracted_blocks: List[int] = field(default_factory=list)
    schedule: Dict[int, Dict[int, str]] = field(default_factory=dict)
    solver_name: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ── Derived properties ────────────────────────────────────────────────────

    @property
    def n_extracted(self) -> int:
        return len(self.extracted_blocks)

    @property
    def is_feasible(self) -> bool:
        return self.status in ("optimal", "feasible")

    @property
    def gap_percent(self) -> float:
        """Optimality gap as a percentage."""
        if self.upper_bound in (float("inf"), 0.0):
            return float("inf")
        return 100.0 * abs(self.upper_bound - self.objective_value) / abs(self.upper_bound)

    # ── Display ───────────────────────────────────────────────────────────────

    def print_summary(self):
        print(f"\n{'─'*50}")
        print(f"  Solver    : {self.solver_name}")
        print(f"  Status    : {self.status}")
        print(f"  Objective : {self.objective_value:,.4f}")
        if self.upper_bound < float("inf"):
            print(f"  UB (LP)   : {self.upper_bound:,.4f}")
            print(f"  Gap       : {self.gap_percent:.2f}%")
        print(f"  Extracted : {self.n_extracted:,} blocks")
        print(f"  Runtime   : {self.runtime_seconds:.2f}s")
        print(f"{'─'*50}\n")

    def to_dict(self) -> Dict:
        return {
            "solver": self.solver_name,
            "status": self.status,
            "objective": self.objective_value,
            "upper_bound": self.upper_bound if self.upper_bound < float("inf") else None,
            "gap_percent": self.gap_percent if self.gap_percent < float("inf") else None,
            "n_extracted": self.n_extracted,
            "runtime_seconds": self.runtime_seconds,
            "metadata": self.metadata,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Abstract base solver
# ─────────────────────────────────────────────────────────────────────────────

class BaseSolver(ABC):
    """
    Abstract base class for all mine scheduling solvers.

    Subclasses implement `_solve()` and this base class handles:
      - Timing
      - Error handling
      - Solution wrapping
    """

    def __init__(self, name: str = "BaseSolver"):
        self.name = name
        self._solution: Optional[Solution] = None

    @abstractmethod
    def _solve(self) -> Solution:
        """Core solve logic — implemented by each subclass."""
        ...

    def solve(self) -> Solution:
        """Public interface: time the solve and handle errors."""
        start = time.perf_counter()
        try:
            solution = self._solve()
        except Exception as e:
            solution = Solution(
                status="error",
                solver_name=self.name,
                metadata={"error": str(e)},
            )
            print(f"[{self.name}] ERROR: {e}")
        solution.runtime_seconds = time.perf_counter() - start
        solution.solver_name = self.name
        self._solution = solution
        return solution

    @property
    def last_solution(self) -> Optional[Solution]:
        return self._solution
