"""
MineLib Optimization Framework
================================
A structured Python codebase for solving open-pit mine scheduling problems
using the MineLib benchmark library (https://mansci-web.uai.cl/minelib/).

Quick start:
    from src.models import generate_toy_instance
    from src.solvers import UPITMaxFlowSolver
    from src.models import UPITInstance

    model = generate_toy_instance(nx=5, ny=5, nz=3)
    instance = UPITInstance(block_model=model)
    solver = UPITMaxFlowSolver(instance)
    sol = solver.solve()
    sol.print_summary()
"""

__version__ = "0.1.0"
__author__ = "Your Name"
