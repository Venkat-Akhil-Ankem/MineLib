"""
src/models/pcpsp_model.py
─────────────────────────
Data container for the Precedence-Constrained Production Scheduling Problem (PCPSP).

Mathematical formulation (Espinoza et al., 2013):

    max  Σ_{t ∈ T} Σ_{b ∈ B} Σ_{d ∈ D}  (v_{b,d} / (1+r)^t) · x_{b,d,t}

    s.t.
        [Precedence]   Σ_{τ≤t} x_{p,·,τ}  ≥  Σ_{τ≤t} x_{b,·,τ}
                       ∀ b ∈ B, p ∈ Pred(b), t ∈ T

        [At most once] Σ_{t ∈ T} Σ_{d ∈ D} x_{b,d,t}  ≤  1      ∀ b ∈ B

        [Mining cap]   L^mining_t ≤ Σ_b Σ_d  w_b · x_{b,d,t} ≤ U^mining_t
                       ∀ t ∈ T

        [Processing]   L^proc_t  ≤ Σ_b  w^ore_b · x_{b,mill,t} ≤ U^proc_t
                       ∀ t ∈ T

        x_{b,d,t} ∈ {0,1}        ∀ b ∈ B, d ∈ D, t ∈ T

Where:
  - T = set of time periods
  - D = set of destinations  (e.g., {mill, waste_dump})
  - r = discount rate per period
  - w_b = tonnage of block b
  - v_{b,d} = economic value of block b if sent to destination d
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class ResourceConstraint:
    """Represents a capacity constraint on a resource in a given time period."""
    name: str
    lower_bounds: List[float]    # L_t for each period t
    upper_bounds: List[float]    # U_t for each period t
    block_coefficients: Dict[int, float] = field(default_factory=dict)  # block_id -> coefficient


@dataclass
class PCPSPInstance:
    """
    Full data for a PCPSP instance.

    Parameters
    ----------
    block_model : BlockModel
        The underlying 3D block model.
    n_periods : int
        Number of scheduling periods (typically 10–30 years).
    destinations : List[str]
        Names of extraction destinations (e.g., ['mill', 'dump']).
    block_values_by_dest : Dict[str, Dict[int, float]]
        Economic value for each (destination, block_id) pair.
    discount_rate : float
        Annual discount rate for NPV calculation (e.g., 0.10 = 10%).
    mining_constraints : List[ResourceConstraint]
        Per-period mining tonnage bounds (upper and optional lower).
    processing_constraints : List[ResourceConstraint]
        Per-period processing (mill) tonnage bounds.
    """
    block_model: object           # BlockModel
    n_periods: int
    destinations: List[str] = field(default_factory=lambda: ["mill", "dump"])
    block_values_by_dest: Dict[str, Dict[int, float]] = field(default_factory=dict)
    discount_rate: float = 0.10
    mining_constraints: List[ResourceConstraint] = field(default_factory=list)
    processing_constraints: List[ResourceConstraint] = field(default_factory=list)
    name: str = ""

    def __post_init__(self):
        if not self.name:
            self.name = self.block_model.name

    @property
    def n_blocks(self):
        return self.block_model.n_blocks

    @property
    def discount_factors(self) -> np.ndarray:
        """Return array of discount factors for each period."""
        return np.array([1.0 / (1 + self.discount_rate) ** t
                         for t in range(1, self.n_periods + 1)])

    def get_block_npv(self, block_id: int, destination: str, period: int) -> float:
        """
        Compute the NPV contribution of extracting block `block_id`
        at `period` and sending it to `destination`.
        """
        raw_value = self.block_values_by_dest.get(destination, {}).get(block_id, 0.0)
        return raw_value * self.discount_factors[period]

    def print_summary(self):
        bm = self.block_model
        print(f"\n[PCPSP Instance: {self.name}]")
        print(f"  Blocks      : {bm.n_blocks:,}")
        print(f"  Precedences : {bm.n_precedences:,}")
        print(f"  Periods     : {self.n_periods}")
        print(f"  Destinations: {self.destinations}")
        print(f"  Discount r  : {self.discount_rate*100:.1f}%")
        print(f"  Mining constraints  : {len(self.mining_constraints)}")
        print(f"  Processing constraints: {len(self.processing_constraints)}\n")
