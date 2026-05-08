"""
src/loaders/upit_loader.py
──────────────────────────
Parser for MineLib UPIT (.upit) and generic block model (.dat) files.

MineLib file format (simplified):
  Line 1:  n_blocks  n_precedences
  Lines 2..n_blocks+1:  block_id  value  [optional: x y z tonnage grade ...]
  Lines n_blocks+2..end:  predecessor_id  block_id

The exact column layout varies between UPIT, CPIT, and PCPSP files.
This loader handles the most common formats described in the MineLib paper.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.models.block_model import Block, BlockModel
from src.models.upit_model import UPITInstance


class UPITLoader:
    """
    Loads a MineLib UPIT instance from a .upit or .dat file.

    Usage
    -----
    >>> loader = UPITLoader("data/raw/kd.upit")
    >>> instance = loader.load()
    >>> instance.block_model.print_summary()
    """

    def __init__(self, filepath: str):
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"Instance file not found: {self.filepath}")

    def load(self) -> UPITInstance:
        """Parse the file and return a UPITInstance."""
        lines = self._read_lines()
        block_model = self._parse(lines)
        return UPITInstance(block_model=block_model, name=self.filepath.stem)

    # ── Internal parsing ──────────────────────────────────────────────────────

    def _read_lines(self) -> List[str]:
        """Read non-empty, non-comment lines."""
        raw = self.filepath.read_text(encoding="utf-8", errors="replace")
        lines = []
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and not stripped.startswith("%"):
                lines.append(stripped)
        return lines

    def _parse(self, lines: List[str]) -> BlockModel:
        """
        Parse MineLib UPIT format.

        Expected structure:
          <n_blocks> <n_precedences>
          <block_id> <value> [<x> <y> <z> <tonnage> <grade>]   (one per block)
          <pred_id> <block_id>                                   (one per precedence)
        """
        idx = 0

        # ── Header ───────────────────────────────────────────────────────────
        header = lines[idx].split()
        idx += 1
        n_blocks = int(header[0])
        n_prec = int(header[1]) if len(header) > 1 else 0

        model = BlockModel(name="unknown")

        # ── Block data ────────────────────────────────────────────────────────
        for _ in range(n_blocks):
            parts = lines[idx].split()
            idx += 1

            block_id = int(parts[0])
            value = float(parts[1])

            # Optional coordinate / attribute columns
            x, y, z = 0, 0, 0
            tonnage = 0.0
            grade = 0.0

            if len(parts) >= 5:
                x, y, z = int(parts[2]), int(parts[3]), int(parts[4])
            if len(parts) >= 6:
                tonnage = float(parts[5])
            if len(parts) >= 7:
                grade = float(parts[6])

            block = Block(
                block_id=block_id,
                x=x, y=y, z=z,
                value=value,
                tonnage=tonnage,
                grade=grade,
            )
            model.add_block(block)

        # ── Precedence arcs ───────────────────────────────────────────────────
        while idx < len(lines):
            parts = lines[idx].split()
            idx += 1
            if len(parts) >= 2:
                pred_id = int(parts[0])
                block_id = int(parts[1])
                model.add_precedence(block_id, pred_id)

        return model


# ─────────────────────────────────────────────────────────────────────────────
# PCPSP Loader
# ─────────────────────────────────────────────────────────────────────────────

class PCPSPLoader:
    """
    Loads a MineLib PCPSP instance from a .pcpsp file.

    PCPSP format (Espinoza et al., 2013):
      <n_blocks> <n_precedences> <n_periods> <n_destinations> <n_attributes>
      [Block data lines — one per block]
      [Precedence lines]
      [Resource constraint lines]

    Each block line contains:
      block_id  tonnage  [value_dest1  value_dest2 ...]  [grade_attr1 ...]

    This loader handles the standard MineLib PCPSP format.
    """

    def __init__(self, filepath: str, discount_rate: float = 0.10):
        self.filepath = Path(filepath)
        self.discount_rate = discount_rate
        if not self.filepath.exists():
            raise FileNotFoundError(f"Instance file not found: {self.filepath}")

    def load(self):
        """Parse the PCPSP file and return a PCPSPInstance."""
        from src.models.pcpsp_model import PCPSPInstance, ResourceConstraint

        lines = self._read_lines()
        return self._parse(lines)

    def _read_lines(self) -> List[str]:
        raw = self.filepath.read_text(encoding="utf-8", errors="replace")
        lines = []
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and not stripped.startswith("%"):
                lines.append(stripped)
        return lines

    def _parse(self, lines: List[str]):
        from src.models.block_model import Block, BlockModel
        from src.models.pcpsp_model import PCPSPInstance, ResourceConstraint

        idx = 0
        header = lines[idx].split()
        idx += 1

        n_blocks = int(header[0])
        n_prec   = int(header[1])
        n_periods = int(header[2])
        n_dest   = int(header[3]) if len(header) > 3 else 2
        destinations = [f"dest_{i}" for i in range(n_dest)]

        model = BlockModel(name=self.filepath.stem)
        block_values_by_dest: Dict[str, Dict[int, float]] = {d: {} for d in destinations}

        # ── Block data ────────────────────────────────────────────────────────
        for _ in range(n_blocks):
            parts = lines[idx].split()
            idx += 1
            block_id = int(parts[0])
            tonnage  = float(parts[1])

            # Values per destination
            values = []
            for d_idx in range(n_dest):
                v = float(parts[2 + d_idx]) if (2 + d_idx) < len(parts) else 0.0
                values.append(v)
                block_values_by_dest[destinations[d_idx]][block_id] = v

            # Use mill (dest_0) value as primary block value
            primary_value = values[0] if values else 0.0
            block = Block(
                block_id=block_id,
                x=0, y=0, z=0,
                value=primary_value,
                tonnage=tonnage,
            )
            model.add_block(block)

        # ── Precedence arcs ───────────────────────────────────────────────────
        for _ in range(n_prec):
            parts = lines[idx].split()
            idx += 1
            if len(parts) >= 2:
                pred_id  = int(parts[0])
                block_id = int(parts[1])
                model.add_precedence(block_id, pred_id)

        # ── Resource constraints ──────────────────────────────────────────────
        mining_constraints = []
        processing_constraints = []

        while idx < len(lines):
            parts = lines[idx].split()
            idx += 1
            if not parts:
                continue
            # Heuristic: if line has 2*n_periods numbers, it's a constraint row
            if len(parts) == 2 * n_periods:
                lbs = [float(parts[t]) for t in range(n_periods)]
                ubs = [float(parts[n_periods + t]) for t in range(n_periods)]
                if not mining_constraints:
                    mining_constraints.append(ResourceConstraint("mining", lbs, ubs))
                else:
                    processing_constraints.append(ResourceConstraint("processing", lbs, ubs))

        from src.models.pcpsp_model import PCPSPInstance
        return PCPSPInstance(
            block_model=model,
            n_periods=n_periods,
            destinations=destinations,
            block_values_by_dest=block_values_by_dest,
            discount_rate=self.discount_rate,
            mining_constraints=mining_constraints,
            processing_constraints=processing_constraints,
            name=self.filepath.stem,
        )
