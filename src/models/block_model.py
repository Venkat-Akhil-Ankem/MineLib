"""
src/models/block_model.py
─────────────────────────
Core data structure representing an open-pit mine block model.

A block model divides the ore body into a regular 3D grid of rectangular
blocks.  Each block has:
  - A unique integer ID
  - 3D coordinates  (i, j, k)  — column, row, bench
  - Economic value  (positive = ore profit, negative = waste cost)
  - Ore grade / tonnage attributes
  - A list of predecessor blocks (blocks that must be extracted first)

This module is problem-agnostic: UPIT, CPIT, and PCPSP all share it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Block dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Block:
    """Represents a single block in the 3D mine model."""

    block_id: int                          # Unique integer identifier
    x: int                                 # Column index
    y: int                                 # Row index
    z: int                                 # Bench (depth) index — 0 = surface
    value: float                           # Economic value (can be negative for waste)
    tonnage: float = 0.0                   # Total tonnage of the block
    ore_tonnage: float = 0.0              # Ore tonnage (sent to mill)
    waste_tonnage: float = 0.0            # Waste tonnage (sent to dump)
    grade: float = 0.0                     # Average ore grade (e.g., % Cu, g/t Au)
    predecessors: List[int] = field(default_factory=list)   # Block IDs that must come first
    attributes: Dict[str, float] = field(default_factory=dict)  # Extra attributes

    def __repr__(self) -> str:
        return (
            f"Block(id={self.block_id}, xyz=({self.x},{self.y},{self.z}), "
            f"value={self.value:.2f}, grade={self.grade:.4f})"
        )

    def is_ore(self) -> bool:
        """Return True if block has positive economic value."""
        return self.value > 0

    def is_waste(self) -> bool:
        """Return True if block is waste (negative or zero value)."""
        return self.value <= 0


# ─────────────────────────────────────────────────────────────────────────────
# BlockModel — the full 3D mine model
# ─────────────────────────────────────────────────────────────────────────────

class BlockModel:
    """
    Container for the full 3D block model of an open-pit mine.

    Attributes
    ----------
    name : str
        Name of the mine / instance (e.g., 'mclaughlin', 'kd').
    blocks : Dict[int, Block]
        Mapping from block_id to Block object.
    nx, ny, nz : int
        Dimensions of the grid (columns, rows, benches).
    block_size_x/y/z : float
        Physical dimensions of each block in metres.
    """

    def __init__(
        self,
        name: str = "unnamed",
        nx: int = 0,
        ny: int = 0,
        nz: int = 0,
        block_size_x: float = 1.0,
        block_size_y: float = 1.0,
        block_size_z: float = 1.0,
    ):
        self.name = name
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.block_size_x = block_size_x
        self.block_size_y = block_size_y
        self.block_size_z = block_size_z
        self.blocks: Dict[int, Block] = {}
        self._precedence_built = False

    # ── Construction helpers ──────────────────────────────────────────────────

    def add_block(self, block: Block) -> None:
        """Add a block to the model."""
        self.blocks[block.block_id] = block

    def add_precedence(self, block_id: int, predecessor_id: int) -> None:
        """Register that `predecessor_id` must be extracted before `block_id`."""
        if block_id in self.blocks:
            if predecessor_id not in self.blocks[block_id].predecessors:
                self.blocks[block_id].predecessors.append(predecessor_id)

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    @property
    def n_precedences(self) -> int:
        return sum(len(b.predecessors) for b in self.blocks.values())

    @property
    def block_ids(self) -> List[int]:
        return list(self.blocks.keys())

    @property
    def values(self) -> np.ndarray:
        """Return array of block values in block_id order."""
        return np.array([self.blocks[bid].value for bid in sorted(self.blocks)])

    @property
    def total_ore_value(self) -> float:
        return sum(b.value for b in self.blocks.values() if b.value > 0)

    @property
    def total_waste_cost(self) -> float:
        return sum(b.value for b in self.blocks.values() if b.value < 0)

    # ── Spatial helpers ───────────────────────────────────────────────────────

    def get_block_by_coords(self, x: int, y: int, z: int) -> Optional[Block]:
        """Look up a block by its grid coordinates."""
        for b in self.blocks.values():
            if b.x == x and b.y == y and b.z == z:
                return b
        return None

    def get_surface_blocks(self) -> List[Block]:
        """Return blocks on the top bench (z = 0), i.e., no predecessors."""
        return [b for b in self.blocks.values() if not b.predecessors]

    def get_blocks_at_bench(self, z: int) -> List[Block]:
        """Return all blocks at a given depth level."""
        return [b for b in self.blocks.values() if b.z == z]

    # ── Statistics ────────────────────────────────────────────────────────────

    def summary(self) -> Dict:
        """Return a dictionary of descriptive statistics about the model."""
        values = self.values
        return {
            "name": self.name,
            "n_blocks": self.n_blocks,
            "n_precedences": self.n_precedences,
            "grid_dimensions": (self.nx, self.ny, self.nz),
            "block_size_m": (self.block_size_x, self.block_size_y, self.block_size_z),
            "total_ore_value": round(self.total_ore_value, 2),
            "total_waste_cost": round(self.total_waste_cost, 2),
            "n_ore_blocks": int(np.sum(values > 0)),
            "n_waste_blocks": int(np.sum(values <= 0)),
            "value_mean": round(float(np.mean(values)), 4),
            "value_std": round(float(np.std(values)), 4),
            "value_min": round(float(np.min(values)), 4),
            "value_max": round(float(np.max(values)), 4),
        }

    def print_summary(self) -> None:
        """Pretty-print the block model summary."""
        s = self.summary()
        print(f"\n{'='*55}")
        print(f"  Block Model: {s['name']}")
        print(f"{'='*55}")
        print(f"  Blocks      : {s['n_blocks']:,}")
        print(f"  Precedences : {s['n_precedences']:,}")
        print(f"  Grid (nx,ny,nz): {s['grid_dimensions']}")
        print(f"  Ore blocks  : {s['n_ore_blocks']:,}  ({100*s['n_ore_blocks']/s['n_blocks']:.1f}%)")
        print(f"  Waste blocks: {s['n_waste_blocks']:,}  ({100*s['n_waste_blocks']/s['n_blocks']:.1f}%)")
        print(f"  Value range : [{s['value_min']:.2f}, {s['value_max']:.2f}]")
        print(f"  Total ore $ : {s['total_ore_value']:,.2f}")
        print(f"  Total waste$: {s['total_waste_cost']:,.2f}")
        print(f"{'='*55}\n")

    # ── Serialization ─────────────────────────────────────────────────────────

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "nx": self.nx, "ny": self.ny, "nz": self.nz,
            "block_size": [self.block_size_x, self.block_size_y, self.block_size_z],
            "blocks": [
                {
                    "id": b.block_id,
                    "x": b.x, "y": b.y, "z": b.z,
                    "value": b.value,
                    "tonnage": b.tonnage,
                    "grade": b.grade,
                    "predecessors": b.predecessors,
                }
                for b in self.blocks.values()
            ],
        }

    def save(self, path: str) -> None:
        """Serialize block model to JSON."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str) -> "BlockModel":
        """Deserialize block model from JSON."""
        data = json.loads(Path(path).read_text())
        model = cls(
            name=data["name"],
            nx=data["nx"], ny=data["ny"], nz=data["nz"],
            block_size_x=data["block_size"][0],
            block_size_y=data["block_size"][1],
            block_size_z=data["block_size"][2],
        )
        for bd in data["blocks"]:
            block = Block(
                block_id=bd["id"],
                x=bd["x"], y=bd["y"], z=bd["z"],
                value=bd["value"],
                tonnage=bd["tonnage"],
                grade=bd["grade"],
                predecessors=bd["predecessors"],
            )
            model.add_block(block)
        return model

    def __repr__(self) -> str:
        return f"BlockModel(name='{self.name}', n_blocks={self.n_blocks:,}, n_precedences={self.n_precedences:,})"


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic toy instance generator (for tests and demos)
# ─────────────────────────────────────────────────────────────────────────────

def generate_toy_instance(
    nx: int = 5,
    ny: int = 5,
    nz: int = 3,
    slope_angle_blocks: int = 1,
    seed: int = 42,
    name: str = "toy",
) -> BlockModel:
    """
    Generate a small synthetic block model for testing.

    Parameters
    ----------
    nx, ny, nz : int
        Grid dimensions.
    slope_angle_blocks : int
        Number of blocks in each horizontal direction that must be
        removed before mining a block one bench deeper (controls slope).
    seed : int
        Random seed for reproducibility.
    name : str
        Name for the generated instance.

    Returns
    -------
    BlockModel
    """
    rng = np.random.default_rng(seed)
    model = BlockModel(name=name, nx=nx, ny=ny, nz=nz)

    block_id = 0
    coord_to_id: Dict[Tuple[int, int, int], int] = {}

    # Create blocks with random values
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                # Deeper blocks more likely to be ore-rich
                value = rng.normal(loc=(z * 0.5 - 1.0), scale=2.0)
                block = Block(
                    block_id=block_id,
                    x=x, y=y, z=z,
                    value=round(float(value), 4),
                    tonnage=1000.0,
                    ore_tonnage=max(0.0, float(value) * 100),
                    waste_tonnage=min(1000.0, 1000.0 - max(0.0, float(value) * 100)),
                    grade=max(0.0, float(rng.normal(0.5 + z * 0.1, 0.2))),
                )
                model.add_block(block)
                coord_to_id[(x, y, z)] = block_id
                block_id += 1

    # Add slope precedences: block (x,y,z) requires blocks within
    # `slope_angle_blocks` radius at bench z-1 to be extracted first.
    s = slope_angle_blocks
    for z in range(1, nz):
        for y in range(ny):
            for x in range(nx):
                bid = coord_to_id[(x, y, z)]
                for dx in range(-s, s + 1):
                    for dy in range(-s, s + 1):
                        px, py, pz = x + dx, y + dy, z - 1
                        if 0 <= px < nx and 0 <= py < ny:
                            pred_id = coord_to_id[(px, py, pz)]
                            model.add_precedence(bid, pred_id)

    return model
