"""
src/models/upit_model.py
────────────────────────
Data container for the Ultimate Pit Limit Problem (UPIT) instance.

Mathematical formulation (Espinoza et al., 2013):

    max  Σ_{b ∈ B}  v_b · x_b

    s.t. x_b  ≤  x_p        ∀ b ∈ B, ∀ p ∈ Pred(b)   [precedence]
         0 ≤ x_b ≤ 1        ∀ b ∈ B

Note: The LP is totally unimodular → optimal solution is always integer.
      Equivalently solved as max-flow / min-cut.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from src.models.block_model import BlockModel


@dataclass
class UPITInstance:
    """Wraps a BlockModel as a UPIT problem instance."""
    block_model: BlockModel
    name: str = ""

    def __post_init__(self):
        if not self.name:
            self.name = self.block_model.name

    @property
    def n_blocks(self):
        return self.block_model.n_blocks

    @property
    def n_precedences(self):
        return self.block_model.n_precedences

    def print_summary(self):
        print(f"\n[UPIT Instance: {self.name}]")
        self.block_model.print_summary()
