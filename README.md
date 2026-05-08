# MineLib Optimization Framework

> A structured, research-grade Python codebase for solving Open-Pit Mine Scheduling Problems using the [MineLib benchmark library](https://mansci-web.uai.cl/minelib/).

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Problem Descriptions](#problem-descriptions)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Datasets (MineLib)](#datasets-minelib)
- [Solvers Implemented](#solvers-implemented)
- [Results](#results)
- [Roadmap](#roadmap)
- [Citation](#citation)

---

## Overview

This repository implements optimization solvers and analysis tools for the three classical open-pit mine scheduling problems from the **MineLib** benchmark library (Espinoza et al., 2013):

| Problem | Acronym | Goal |
|---------|---------|------|
| Ultimate Pit Limit Problem | **UPIT** | Maximize undiscounted value subject to precedence |
| Constrained Pit Limit Problem | **CPIT** | UPIT + resource/capacity constraints |
| Precedence-Constrained Production Scheduling | **PCPSP** | Maximize NPV over multiple time periods |

The library contains instances ranging from **~1,000 to 6,000,000 blocks** and up to **73 million precedence relations** — making it a true benchmark for scalable optimization research.

---

## Problem Descriptions

### UPIT — Ultimate Pit Limit Problem
Given a 3D block model of the mine:
- **Objective:** Maximize total undiscounted economic value of extracted blocks
- **Constraints:** Geospatial slope/precedence constraints (a block can only be extracted after its overlying blocks)
- **Solution method:** Solvable as a max-flow / min-cut (totally unimodular LP)

### CPIT — Constrained Pit Limit Problem
Extends UPIT with:
- Upper bounds on total mining and processing tonnage
- Resource constraints (e.g., total ore per period)
- Solved as a MIP or relaxation-based approach

### PCPSP — Precedence Constrained Production Scheduling
Multi-period scheduling:
- **Objective:** Maximize Net Present Value (NPV) with discounting
- **Constraints:** Precedence + upper/lower bounds on mining/processing per period + multiple destinations (mill, dump)
- Hardest problem class; requires heuristics or decomposition for large instances

---

## Repository Structure

```
minelib-optimization/
│
├── README.md
├── requirements.txt
├── setup.py
├── .gitignore
│
├── configs/                    # Solver and experiment configurations (YAML)
│   ├── default.yaml
│   └── experiments/
│
├── data/
│   ├── raw/                    # Downloaded MineLib .dat files (not tracked by git)
│   ├── processed/              # Parsed & serialized instances
│   └── instances/              # Small synthetic toy instances for testing
│
├── src/
│   ├── __init__.py
│   ├── loaders/                # MineLib .dat file parsers
│   │   ├── __init__.py
│   │   ├── base_loader.py
│   │   ├── upit_loader.py
│   │   ├── cpit_loader.py
│   │   └── pcpsp_loader.py
│   │
│   ├── models/                 # Mathematical model definitions
│   │   ├── __init__.py
│   │   ├── block_model.py
│   │   ├── upit_model.py
│   │   ├── cpit_model.py
│   │   └── pcpsp_model.py
│   │
│   ├── solvers/                # Optimization solvers
│   │   ├── __init__.py
│   │   ├── base_solver.py
│   │   ├── upit_maxflow.py     # Pseudoflow / max-flow for UPIT
│   │   ├── mip_solver.py       # MIP via PuLP / OR-Tools / Gurobi
│   │   ├── lp_relaxation.py    # LP relaxation + rounding
│   │   └── heuristics/
│   │       ├── __init__.py
│   │       ├── greedy.py
│   │       ├── sliding_window.py
│   │       └── local_search.py
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── precedence.py       # Precedence graph utilities
│   │   ├── npv.py              # NPV calculation utilities
│   │   ├── metrics.py          # Solution quality metrics
│   │   └── io_utils.py         # Save/load results
│   │
│   └── visualization/
│       ├── __init__.py
│       ├── block_viz.py        # 3D block model visualization
│       └── schedule_viz.py     # Schedule Gantt / timeline plots
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_upit_demo.ipynb
│   ├── 03_pcpsp_demo.ipynb
│   └── 04_results_analysis.ipynb
│
├── scripts/
│   ├── download_data.py        # Download MineLib instances
│   ├── run_upit.py             # CLI: solve UPIT instances
│   ├── run_pcpsp.py            # CLI: solve PCPSP instances
│   └── benchmark.py            # Batch benchmark runner
│
├── tests/
│   ├── __init__.py
│   ├── test_loaders.py
│   ├── test_solvers.py
│   └── test_utils.py
│
├── results/                    # Solver output logs and solution files
│   └── .gitkeep
│
└── docs/
    ├── problem_formulations.md  # Full mathematical formulations
    ├── solver_guide.md
    └── ml_roadmap.md            # Future ML integration plan
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/minelib-optimization.git
cd minelib-optimization

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate          # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install the package in editable mode
pip install -e .
```

### Optional: Gurobi / CPLEX
For commercial-grade MIP solving, install [Gurobi](https://www.gurobi.com/) (free academic license available) or [IBM CPLEX](https://www.ibm.com/products/ilog-cplex-optimization-studio). The codebase defaults to the open-source **CBC** solver via PuLP if neither is available.

---

## Quick Start

### 1. Download MineLib Data

```bash
python scripts/download_data.py --instance kd --problem upit
```

### 2. Solve UPIT (Ultimate Pit)

```bash
python scripts/run_upit.py --instance data/raw/kd.upit --solver maxflow
```

### 3. Solve PCPSP (Production Scheduling)

```bash
python scripts/run_pcpsp.py --instance data/raw/mclaughlin.pcpsp --solver mip --periods 10
```

### 4. Python API

```python
from src.loaders import UPITLoader
from src.solvers import UPITMaxFlowSolver
from src.visualization import plot_pit_limit

# Load instance
loader = UPITLoader("data/raw/kd.upit")
instance = loader.load()

# Solve
solver = UPITMaxFlowSolver(instance)
solution = solver.solve()

print(f"Optimal value: {solution.objective_value:,.2f}")
print(f"Blocks extracted: {solution.n_extracted} / {instance.n_blocks}")

# Visualize
plot_pit_limit(instance, solution)
```

---

## Datasets (MineLib)

MineLib datasets must be downloaded manually from:
👉 **https://mansci-web.uai.cl/minelib/Datasets.xhtml**

| Instance | Problem | Blocks | Precedences | Periods |
|----------|---------|--------|-------------|---------|
| `kd`     | UPIT/CPIT | ~20K | ~100K | — / 10 |
| `mclaughlin` | UPIT/CPIT/PCPSP | ~10K | ~45K | 10 |
| `marvin` | UPIT/CPIT/PCPSP | ~53K | ~260K | 15 |
| `p4hd` | CPIT/PCPSP | ~160K | ~750K | 15 |
| `sm2`    | PCPSP | ~130K | ~650K | 20 |
| `zuck_small` | UPIT | ~50K | ~200K | — |
| `zuck_medium` | UPIT | ~200K | ~1M | — |
| `zuck_large` | UPIT | ~600K | ~3M | — |
| `w23`    | UPIT | ~6M | ~30M | — |

Place downloaded `.dat` files inside `data/raw/`.

---

## Solvers Implemented

| Solver | Problems | Algorithm | Notes |
|--------|----------|-----------|-------|
| `UPITMaxFlowSolver` | UPIT | Pseudoflow / Max-flow | Exact, polynomial |
| `CPITMIPSolver` | CPIT | MIP via PuLP | Exact, needs CBC/Gurobi |
| `PCPSPMIPSolver` | PCPSP | MIP via PuLP | Exact, slow on large |
| `LPRelaxationSolver` | CPIT/PCPSP | LP relaxation | Provides upper bound |
| `GreedySolver` | PCPSP | Greedy heuristic | Fast, suboptimal |
| `SlidingWindowSolver` | PCPSP | Sliding window heuristic | Good quality, scalable |
| `LocalSearchSolver` | PCPSP | Local search | Improves any solution |

---

## Results

Results are logged to `results/` in JSON format with:
- Instance name, solver, parameters
- Objective value (and % gap to best known if available)
- Runtime
- Solution extraction schedule

---

## Roadmap

### Phase 1 — Core Optimization (current)
- [x] MineLib data loaders (UPIT, CPIT, PCPSP)
- [x] Block model abstraction
- [x] UPIT max-flow solver
- [x] MIP solver (PuLP/CBC)
- [x] LP relaxation
- [x] Greedy & sliding window heuristics
- [x] Visualization

### Phase 2 — Machine Learning Integration (next)
- [ ] GNN-based block value prediction
- [ ] Reinforcement Learning for scheduling decisions
- [ ] ML-guided branching for MIP
- [ ] Feature engineering from block models

### Phase 3 — LLM Integration (future)
- [ ] Natural language interface for problem setup
- [ ] LLM-assisted hyperparameter tuning
- [ ] Automated experiment reporting

---

## Citation

If you use this codebase or the MineLib datasets in your research, please cite:

```bibtex
@article{espinoza2013minelib,
  title     = {MineLib: A library of open pit mining problems},
  author    = {Espinoza, Daniel and Goycoolea, Marcos and Moreno, Eduardo and Newman, Alexandra},
  journal   = {Annals of Operations Research},
  volume    = {206},
  number    = {1},
  pages     = {93--114},
  year      = {2013},
  publisher = {Springer},
  doi       = {10.1007/s10479-012-1258-3}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

**Note:** MineLib datasets are licensed under [Creative Commons Attribution-ShareAlike 3.0](http://creativecommons.org/licenses/by-sa/3.0/). Please respect attribution requirements when using them.
