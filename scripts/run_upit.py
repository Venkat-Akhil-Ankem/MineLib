"""
scripts/run_upit.py
────────────────────
Command-line interface for solving UPIT instances.

Usage:
    python scripts/run_upit.py --instance data/raw/kd.upit --solver maxflow
    python scripts/run_upit.py --instance data/raw/kd.upit --solver mip
    python scripts/run_upit.py --toy --nx 8 --ny 8 --nz 4
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import UPITInstance, generate_toy_instance
from src.solvers import UPITMaxFlowSolver
from src.utils import check_solution_feasibility, save_solution
from src.visualization import plot_cross_section, plot_value_heatmap


def main():
    parser = argparse.ArgumentParser(
        description="Solve UPIT (Ultimate Pit Limit) instances from MineLib",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--instance", type=str, default=None,
                        help="Path to .upit instance file")
    parser.add_argument("--solver", type=str, default="maxflow",
                        choices=["maxflow"],
                        help="Solver to use (default: maxflow)")
    parser.add_argument("--toy", action="store_true",
                        help="Use a synthetic toy instance")
    parser.add_argument("--nx", type=int, default=6, help="Toy instance: columns")
    parser.add_argument("--ny", type=int, default=6, help="Toy instance: rows")
    parser.add_argument("--nz", type=int, default=4, help="Toy instance: benches")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for toy instance")
    parser.add_argument("--save", action="store_true", help="Save solution to results/")
    parser.add_argument("--plot", action="store_true", help="Show visualization")
    args = parser.parse_args()

    # ── Load instance ──────────────────────────────────────────────────────────
    if args.toy:
        print(f"[UPIT] Generating toy instance ({args.nx}×{args.ny}×{args.nz})...")
        model = generate_toy_instance(nx=args.nx, ny=args.ny, nz=args.nz, seed=args.seed)
        instance = UPITInstance(block_model=model, name=f"toy_{args.nx}x{args.ny}x{args.nz}")
    elif args.instance:
        from src.loaders import UPITLoader
        print(f"[UPIT] Loading instance: {args.instance}")
        instance = UPITLoader(args.instance).load()
    else:
        print("Error: Provide --instance <path> or use --toy")
        parser.print_help()
        sys.exit(1)

    instance.print_summary()

    # ── Solve ──────────────────────────────────────────────────────────────────
    print(f"[UPIT] Running solver: {args.solver}")
    if args.solver == "maxflow":
        solver = UPITMaxFlowSolver(instance)
    else:
        raise ValueError(f"Unknown solver: {args.solver}")

    solution = solver.solve()
    solution.print_summary()

    # ── Verify feasibility ─────────────────────────────────────────────────────
    feasible, violations = check_solution_feasibility(
        instance.block_model, solution.extracted_blocks
    )
    if feasible:
        print("[✓] Solution passes precedence feasibility check.")
    else:
        print(f"[!] WARNING: {len(violations)} precedence violations found!")
        for v in violations[:5]:
            print(f"    Block {v[0]} in pit but predecessor {v[1]} is not.")

    # ── Save ───────────────────────────────────────────────────────────────────
    if args.save:
        save_solution(solution, instance.name)

    # ── Visualize ─────────────────────────────────────────────────────────────
    if args.plot:
        import matplotlib.pyplot as plt
        fig1 = plot_cross_section(instance.block_model, solution)
        fig2 = plot_value_heatmap(instance.block_model, bench=0)
        plt.show()

    return solution


if __name__ == "__main__":
    main()
