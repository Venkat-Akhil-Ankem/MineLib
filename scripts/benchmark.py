"""
scripts/benchmark.py
─────────────────────
Batch benchmark runner: solve multiple instances with multiple solvers
and produce a comparison report.

Usage:
    python scripts/benchmark.py --problem upit --toy-sizes 4x4x3,6x6x4,8x8x5
    python scripts/benchmark.py --problem pcpsp --toy-sizes 4x4x3 --periods 5
    python scripts/benchmark.py --instance-dir data/raw --problem upit
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import save_benchmark_results, print_comparison_table
from src.solvers.base_solver import Solution


def run_upit_benchmark(sizes: List[Tuple[int, int, int]]) -> List[dict]:
    from src.models import generate_toy_instance, UPITInstance
    from src.solvers import UPITMaxFlowSolver
    from src.utils import check_solution_feasibility

    results = []
    for nx, ny, nz in sizes:
        name = f"toy_{nx}x{ny}x{nz}"
        print(f"\n{'='*55}")
        print(f"  Instance: {name}")
        print(f"{'='*55}")
        model = generate_toy_instance(nx=nx, ny=ny, nz=nz)
        instance = UPITInstance(block_model=model, name=name)
        instance.print_summary()

        solver = UPITMaxFlowSolver(instance)
        sol = solver.solve()
        sol.print_summary()

        feasible, violations = check_solution_feasibility(model, sol.extracted_blocks)
        record = sol.to_dict()
        record.update({
            "instance": name,
            "n_blocks": model.n_blocks,
            "n_precedences": model.n_precedences,
            "feasible": feasible,
            "n_violations": len(violations),
        })
        results.append(record)

    return results


def run_pcpsp_benchmark(sizes: List[Tuple[int, int, int]], n_periods: int) -> List[dict]:
    from scripts.run_pcpsp import _make_toy_pcpsp
    from src.solvers import GreedySolver, SlidingWindowSolver, LocalSearchSolver

    all_results = []
    solvers_cfg = [
        ("greedy",         lambda inst: GreedySolver(inst)),
        ("sliding_w3",     lambda inst: SlidingWindowSolver(inst, window_size=3)),
        ("local_search",   lambda inst: LocalSearchSolver(inst, n_iterations=200)),
    ]

    for nx, ny, nz in sizes:
        name = f"toy_{nx}x{ny}x{nz}_T{n_periods}"
        print(f"\n{'='*55}")
        print(f"  Instance: {name}")
        print(f"{'='*55}")

        instance = _make_toy_pcpsp(nx=nx, ny=ny, nz=nz, n_periods=n_periods)
        instance.print_summary()

        instance_sols = []
        for solver_name, solver_factory in solvers_cfg:
            print(f"  Running: {solver_name} ...")
            solver = solver_factory(instance)
            sol = solver.solve()
            record = sol.to_dict()
            record["instance"] = name
            all_results.append(record)
            instance_sols.append(sol)

        print_comparison_table(instance_sols)

    return all_results


def parse_sizes(size_str: str) -> List[Tuple[int, int, int]]:
    """Parse comma-separated 'NxNxN' strings."""
    sizes = []
    for s in size_str.split(","):
        parts = s.strip().split("x")
        if len(parts) == 3:
            sizes.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return sizes


def main():
    parser = argparse.ArgumentParser(description="MineLib Benchmark Runner")
    parser.add_argument("--problem", choices=["upit", "pcpsp", "all"], default="upit")
    parser.add_argument("--toy-sizes", type=str, default="4x4x3,5x5x4,6x6x4",
                        help="Comma-separated grid sizes, e.g., '4x4x3,6x6x4'")
    parser.add_argument("--periods", type=int, default=5, help="Number of periods (PCPSP)")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    sizes = parse_sizes(args.toy_sizes)
    print(f"\n[Benchmark] Problem: {args.problem.upper()}")
    print(f"[Benchmark] Sizes  : {sizes}")

    all_results = []
    if args.problem in ("upit", "all"):
        results = run_upit_benchmark(sizes)
        all_results.extend(results)

    if args.problem in ("pcpsp", "all"):
        results = run_pcpsp_benchmark(sizes, args.periods)
        all_results.extend(results)

    out = save_benchmark_results(all_results, output_dir=args.output_dir)
    print(f"\n[Benchmark] Done. Results saved to: {out}")


if __name__ == "__main__":
    main()
