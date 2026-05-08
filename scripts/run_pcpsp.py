"""
scripts/run_pcpsp.py
─────────────────────
Command-line interface for solving PCPSP instances.

Usage:
    python scripts/run_pcpsp.py --toy --solver greedy
    python scripts/run_pcpsp.py --toy --solver sliding_window --window 5
    python scripts/run_pcpsp.py --toy --solver local_search --iterations 300
    python scripts/run_pcpsp.py --instance data/raw/mclaughlin.pcpsp --solver greedy
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import generate_toy_instance, UPITInstance
from src.utils import check_schedule_feasibility, save_solution, print_comparison_table


def _make_toy_pcpsp(nx=6, ny=6, nz=4, n_periods=5, discount_rate=0.10, seed=42):
    """Create a synthetic PCPSP instance from a toy block model."""
    from src.models import BlockModel
    from src.models.pcpsp_model import PCPSPInstance, ResourceConstraint
    import numpy as np

    model = generate_toy_instance(nx=nx, ny=ny, nz=nz, seed=seed, name="toy_pcpsp")

    # Assign values per destination: mill gets block value, dump gets -cost
    destinations = ["mill", "dump"]
    block_values_by_dest = {"mill": {}, "dump": {}}
    for bid, block in model.blocks.items():
        block_values_by_dest["mill"][bid] = block.value
        block_values_by_dest["dump"][bid] = -abs(block.value) * 0.1  # small negative

    # Total tonnage per period: ~20% of all blocks per period
    total_tonnage = sum(b.tonnage for b in model.blocks.values())
    period_capacity = total_tonnage / n_periods * 1.5  # some slack

    mining_constraints = [
        ResourceConstraint(
            name="mining",
            lower_bounds=[0.0] * n_periods,
            upper_bounds=[period_capacity] * n_periods,
        )
    ]
    processing_constraints = [
        ResourceConstraint(
            name="processing",
            lower_bounds=[0.0] * n_periods,
            upper_bounds=[period_capacity * 0.7] * n_periods,
        )
    ]

    return PCPSPInstance(
        block_model=model,
        n_periods=n_periods,
        destinations=destinations,
        block_values_by_dest=block_values_by_dest,
        discount_rate=discount_rate,
        mining_constraints=mining_constraints,
        processing_constraints=processing_constraints,
        name=f"toy_{nx}x{ny}x{nz}_T{n_periods}",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Solve PCPSP instances from MineLib"
    )
    parser.add_argument("--instance", type=str, default=None,
                        help="Path to .pcpsp instance file")
    parser.add_argument("--solver", type=str, default="greedy",
                        choices=["greedy", "sliding_window", "local_search", "mip", "all"],
                        help="Solver to use (default: greedy)")
    parser.add_argument("--toy", action="store_true", help="Use synthetic toy instance")
    parser.add_argument("--nx", type=int, default=6)
    parser.add_argument("--ny", type=int, default=6)
    parser.add_argument("--nz", type=int, default=4)
    parser.add_argument("--periods", type=int, default=5, help="Number of periods")
    parser.add_argument("--discount", type=float, default=0.10, help="Discount rate")
    parser.add_argument("--window", type=int, default=4, help="Sliding window size")
    parser.add_argument("--iterations", type=int, default=300,
                        help="Local search iterations")
    parser.add_argument("--time-limit", type=int, default=300, help="MIP time limit (s)")
    parser.add_argument("--save", action="store_true", help="Save solution to results/")
    parser.add_argument("--plot", action="store_true", help="Show visualizations")
    args = parser.parse_args()

    # ── Load instance ──────────────────────────────────────────────────────────
    if args.toy:
        print(f"[PCPSP] Generating toy instance...")
        from src.models.pcpsp_model import PCPSPInstance
        instance = _make_toy_pcpsp(
            nx=args.nx, ny=args.ny, nz=args.nz,
            n_periods=args.periods, discount_rate=args.discount,
        )
    elif args.instance:
        from src.loaders import PCPSPLoader
        print(f"[PCPSP] Loading: {args.instance}")
        instance = PCPSPLoader(args.instance, discount_rate=args.discount).load()
    else:
        print("Error: provide --instance or use --toy")
        sys.exit(1)

    instance.print_summary()

    # ── Build solver(s) ────────────────────────────────────────────────────────
    from src.solvers import GreedySolver, SlidingWindowSolver, LocalSearchSolver, PCPSPMIPSolver

    def run_solver(name):
        if name == "greedy":
            return GreedySolver(instance).solve()
        elif name == "sliding_window":
            return SlidingWindowSolver(instance, window_size=args.window).solve()
        elif name == "local_search":
            init = GreedySolver(instance).solve()
            return LocalSearchSolver(instance, initial_solution=init,
                                     n_iterations=args.iterations).solve()
        elif name == "mip":
            return PCPSPMIPSolver(instance, time_limit=args.time_limit).solve()
        else:
            raise ValueError(f"Unknown solver: {name}")

    if args.solver == "all":
        solvers_to_run = ["greedy", "sliding_window", "local_search"]
        solutions = []
        for s in solvers_to_run:
            print(f"\n[PCPSP] Running: {s}")
            sol = run_solver(s)
            solutions.append(sol)
            sol.print_summary()
        print("\n[Comparison]")
        print_comparison_table(solutions)
    else:
        print(f"\n[PCPSP] Running: {args.solver}")
        sol = run_solver(args.solver)
        sol.print_summary()

        # Feasibility check
        feasible, violations = check_schedule_feasibility(instance.block_model, sol.schedule)
        if feasible:
            print("[✓] Schedule passes temporal precedence check.")
        else:
            print(f"[!] WARNING: {len(violations)} temporal precedence violations!")

        if args.save:
            save_solution(sol, instance.name)

        if args.plot:
            import matplotlib.pyplot as plt
            from src.visualization import plot_cashflow, plot_blocks_per_period
            fig1 = plot_cashflow(sol, instance, instance.block_model)
            fig2 = plot_blocks_per_period(sol, instance.block_model, instance.n_periods)
            plt.show()


if __name__ == "__main__":
    main()
