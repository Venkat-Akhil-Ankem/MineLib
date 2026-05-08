# Solver Guide

This document explains when and how to use each solver in the framework.

---

## Choosing a Solver

```
Your instance is...
│
├── UPIT (no capacity, single period)?
│     └── → UPITMaxFlowSolver  (always exact, fast)
│
├── CPIT or PCPSP, small instance (< 2,000 blocks)?
│     └── → PCPSPMIPSolver  (exact with CBC or Gurobi)
│
├── PCPSP, medium instance (2K–50K blocks)?
│     ├── Need fast feasible solution?  → GreedySolver
│     ├── Need better quality?          → SlidingWindowSolver (W=4 or 5)
│     └── Have a solution, want more?  → LocalSearchSolver
│
└── PCPSP, large instance (> 50K blocks)?
      ├── GreedySolver  (always feasible, very fast)
      └── SlidingWindowSolver with small W=3 and time limit
```

---

## UPITMaxFlowSolver

```python
from src.solvers import UPITMaxFlowSolver
solver = UPITMaxFlowSolver(instance, scale_factor=1e4)
sol = solver.solve()
```

**Parameters:**
- `scale_factor`: Block values are multiplied by this and rounded to integers
  for the integer max-flow algorithm. Use `1e4` (default) for 4 decimal places.
  Increase to `1e6` if your block values have more precision.

**Notes:**
- Always returns the globally optimal solution
- Optimality gap is always 0.0
- Runtime is O(n³) with NetworkX; replace with PyMaxflow for large instances

---

## PCPSPMIPSolver

```python
from src.solvers import PCPSPMIPSolver
solver = PCPSPMIPSolver(
    instance,
    time_limit=3600,    # seconds
    mip_gap=0.01,       # 1% gap
    solver_name='CBC',  # or 'GUROBI', 'CPLEX'
    relax=False,        # True = LP relaxation only
)
sol = solver.solve()
```

**Parameters:**
- `time_limit`: Stop after this many seconds (returns best feasible solution found)
- `mip_gap`: Accept a solution within this % of optimal. Set 0.0 for proven optimal.
- `relax`: Set `True` to solve the LP relaxation. Returns an upper bound quickly.
- `solver_name`: Backend solver. `'CBC'` is open-source (bundled with PuLP).
  `'GUROBI'` is much faster but requires a license.

**Practical tip:** For any instance > 1,000 blocks, the MIP will likely time out
before proving optimality. Use `relax=True` to get an upper bound, and use
heuristics for the feasible solution.

---

## GreedySolver

```python
from src.solvers import GreedySolver
solver = GreedySolver(instance, priority='npv_per_tonne')
sol = solver.solve()
```

**Priority options:**
- `'npv_per_tonne'` (default): NPV per unit of mining tonnage — good balance
- `'npv'`: Raw NPV — extracts highest-value blocks first
- `'grade'`: Ore grade — useful when grade uncertainty is high

**Notes:**
- Always produces a feasible schedule in O(n · T · log n) time
- Quality depends heavily on the priority metric and capacity tightness
- Use as a warm start for LocalSearchSolver

---

## SlidingWindowSolver

```python
from src.solvers import SlidingWindowSolver
solver = SlidingWindowSolver(
    instance,
    window_size=5,
    time_limit_per_window=120,
    mip_gap=0.02,
    solver_backend='CBC',
)
sol = solver.solve()
```

**Parameters:**
- `window_size` (W): Number of periods in each sub-MIP. Larger = better quality
  but exponentially slower. Rule of thumb:
  - W=2–3 for instances > 50K blocks
  - W=4–5 for instances 5K–50K blocks
  - W=7+ for small instances
- `time_limit_per_window`: CBC time limit per sub-problem. Increase for better quality.
- `fallback_to_greedy`: If a window MIP fails (timeout), fall back to greedy.

**How to tune W:** Run with W=3, W=4, W=5 and plot NPV vs runtime. Pick the
knee of the curve — typically W=4 or W=5 gives 90%+ of the quality gain.

---

## LocalSearchSolver

```python
from src.solvers import LocalSearchSolver, GreedySolver

# Get initial solution first
init_sol = GreedySolver(instance).solve()
# or: init_sol = SlidingWindowSolver(instance).solve()

solver = LocalSearchSolver(
    instance,
    initial_solution=init_sol,
    n_iterations=500,
    move_type='both',   # 'shift' | 'swap' | 'both'
    seed=42,
)
sol = solver.solve()
```

**Parameters:**
- `n_iterations`: More = better quality but slower. Start with 300–500.
- `move_type`:
  - `'shift'`: Move a block from period t to period t'. Good for freeing capacity.
  - `'swap'`: Swap periods of two blocks. Good for reordering.
  - `'both'`: Randomly mix both move types (usually best).

**Extension ideas for research:**
1. Simulated annealing (accept some worsening moves)
2. Tabu search (forbid recently-reversed moves)
3. Adaptive Large Neighbourhood Search (ALNS) — destroy and repair parts of schedule
4. Population-based search (multiple solutions simultaneously)

---

## Combining Solvers (Pipeline Pattern)

The most effective approach is to pipeline solvers:

```python
from src.solvers import GreedySolver, SlidingWindowSolver, LocalSearchSolver

# Stage 1: Quick feasible solution
greedy  = GreedySolver(instance).solve()
print(f'Greedy NPV: {greedy.objective_value:.3f}')

# Stage 2: Better solution with sliding window
sw = SlidingWindowSolver(instance, window_size=4).solve()
print(f'Sliding Window NPV: {sw.objective_value:.3f}')

# Stage 3: Use the best of the two as starting point for local search
best_init = max([greedy, sw], key=lambda s: s.objective_value)
final = LocalSearchSolver(instance, initial_solution=best_init,
                          n_iterations=500).solve()
print(f'Final NPV (after LS): {final.objective_value:.3f}')
```

---

## Adding Your Own Solver

To add a new solver, subclass `BaseSolver`:

```python
from src.solvers.base_solver import BaseSolver, Solution

class MySolver(BaseSolver):
    def __init__(self, instance):
        super().__init__(name='MySolver')
        self.instance = instance

    def _solve(self) -> Solution:
        # Your algorithm here
        ...
        return Solution(
            status='feasible',
            objective_value=npv,
            extracted_blocks=extracted,
            schedule=schedule,
        )
```

The base class automatically times your solver and wraps exceptions.

---

## Gurobi Setup (Recommended for Research)

Gurobi is 10–100× faster than CBC for MIP solving. Free academic licenses
are available.

1. Register at https://www.gurobi.com/academia/academic-program-and-licenses/
2. Install: `pip install gurobipy`
3. Activate license: `grbgetkey <your-key>`
4. Use in solver: `PCPSPMIPSolver(instance, solver_name='GUROBI')`
