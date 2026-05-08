"""
tests/test_solvers.py
──────────────────────
Unit and integration tests for all solvers.

Run with:
    pytest tests/ -v
    pytest tests/ -v --cov=src --cov-report=term-missing
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import generate_toy_instance, UPITInstance
from src.models.pcpsp_model import PCPSPInstance, ResourceConstraint
from src.solvers import UPITMaxFlowSolver, GreedySolver, SlidingWindowSolver, LocalSearchSolver
from src.utils import (
    check_solution_feasibility,
    check_schedule_feasibility,
    is_topologically_valid,
    topological_sort,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def tiny_model():
    """3x3x2 block model (18 blocks)."""
    return generate_toy_instance(nx=3, ny=3, nz=2, seed=0)


@pytest.fixture
def small_model():
    """5x5x3 block model (75 blocks)."""
    return generate_toy_instance(nx=5, ny=5, nz=3, seed=42)


@pytest.fixture
def upit_instance(small_model):
    return UPITInstance(block_model=small_model, name="test_upit")


@pytest.fixture
def pcpsp_instance(small_model):
    destinations = ["mill", "dump"]
    block_values_by_dest = {
        "mill": {bid: b.value for bid, b in small_model.blocks.items()},
        "dump": {bid: -0.1 * abs(b.value) for bid, b in small_model.blocks.items()},
    }
    total_tonnage = sum(b.tonnage for b in small_model.blocks.values())
    cap = total_tonnage / 3 * 2

    return PCPSPInstance(
        block_model=small_model,
        n_periods=4,
        destinations=destinations,
        block_values_by_dest=block_values_by_dest,
        discount_rate=0.10,
        mining_constraints=[
            ResourceConstraint("mining", [0.0]*4, [cap]*4)
        ],
        processing_constraints=[
            ResourceConstraint("processing", [0.0]*4, [cap * 0.8]*4)
        ],
        name="test_pcpsp",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Block model tests
# ─────────────────────────────────────────────────────────────────────────────

class TestBlockModel:
    def test_block_count(self, small_model):
        assert small_model.n_blocks == 5 * 5 * 3

    def test_precedences_exist(self, small_model):
        assert small_model.n_precedences > 0

    def test_is_dag(self, small_model):
        assert is_topologically_valid(small_model)

    def test_topological_sort_length(self, small_model):
        order = topological_sort(small_model)
        assert len(order) == small_model.n_blocks

    def test_summary_keys(self, small_model):
        s = small_model.summary()
        assert "n_blocks" in s
        assert "n_precedences" in s
        assert "total_ore_value" in s

    def test_surface_blocks_have_no_predecessors(self, small_model):
        surface = small_model.get_surface_blocks()
        for b in surface:
            assert len(b.predecessors) == 0


# ─────────────────────────────────────────────────────────────────────────────
# UPIT solver tests
# ─────────────────────────────────────────────────────────────────────────────

class TestUPITMaxFlowSolver:
    def test_returns_solution(self, upit_instance):
        solver = UPITMaxFlowSolver(upit_instance)
        sol = solver.solve()
        assert sol is not None

    def test_status_optimal(self, upit_instance):
        sol = UPITMaxFlowSolver(upit_instance).solve()
        assert sol.status in ("optimal", "feasible")

    def test_extracted_blocks_nonempty(self, upit_instance):
        sol = UPITMaxFlowSolver(upit_instance).solve()
        assert sol.n_extracted > 0

    def test_extracted_subset_of_all_blocks(self, upit_instance):
        sol = UPITMaxFlowSolver(upit_instance).solve()
        all_ids = set(upit_instance.block_model.block_ids)
        for bid in sol.extracted_blocks:
            assert bid in all_ids

    def test_precedence_feasibility(self, upit_instance):
        sol = UPITMaxFlowSolver(upit_instance).solve()
        feasible, violations = check_solution_feasibility(
            upit_instance.block_model, sol.extracted_blocks
        )
        assert feasible, f"Precedence violations: {violations[:3]}"

    def test_objective_positive_or_zero(self, upit_instance):
        sol = UPITMaxFlowSolver(upit_instance).solve()
        # We can always choose to extract nothing (value = 0)
        assert sol.objective_value >= -1e-6

    def test_gap_zero_for_upit(self, upit_instance):
        sol = UPITMaxFlowSolver(upit_instance).solve()
        assert sol.optimality_gap == 0.0

    def test_runtime_recorded(self, upit_instance):
        sol = UPITMaxFlowSolver(upit_instance).solve()
        assert sol.runtime_seconds > 0

    def test_tiny_instance(self, tiny_model):
        instance = UPITInstance(block_model=tiny_model, name="tiny")
        sol = UPITMaxFlowSolver(instance).solve()
        feasible, _ = check_solution_feasibility(tiny_model, sol.extracted_blocks)
        assert feasible

    def test_all_waste_model(self):
        """If all blocks are waste, nothing should be extracted."""
        from src.models.block_model import Block, BlockModel
        model = BlockModel(name="all_waste", nx=3, ny=3, nz=2)
        for i in range(18):
            model.add_block(Block(block_id=i, x=i%3, y=(i//3)%3, z=i//9,
                                  value=-1.0, tonnage=1.0))
        inst = UPITInstance(block_model=model, name="all_waste")
        sol = UPITMaxFlowSolver(inst).solve()
        assert sol.n_extracted == 0


# ─────────────────────────────────────────────────────────────────────────────
# PCPSP Greedy Solver tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGreedySolver:
    def test_returns_solution(self, pcpsp_instance):
        sol = GreedySolver(pcpsp_instance).solve()
        assert sol is not None

    def test_status_feasible(self, pcpsp_instance):
        sol = GreedySolver(pcpsp_instance).solve()
        assert sol.is_feasible

    def test_schedule_nonempty(self, pcpsp_instance):
        sol = GreedySolver(pcpsp_instance).solve()
        assert len(sol.schedule) > 0

    def test_schedule_feasibility(self, pcpsp_instance):
        sol = GreedySolver(pcpsp_instance).solve()
        feasible, violations = check_schedule_feasibility(
            pcpsp_instance.block_model, sol.schedule
        )
        assert feasible, f"Schedule violations: {violations[:3]}"

    def test_period_indices_valid(self, pcpsp_instance):
        sol = GreedySolver(pcpsp_instance).solve()
        T = pcpsp_instance.n_periods
        for bid, period_dest in sol.schedule.items():
            for t in period_dest:
                assert 0 <= t < T

    def test_each_block_once(self, pcpsp_instance):
        """Each block should appear in at most one period."""
        sol = GreedySolver(pcpsp_instance).solve()
        for bid, period_dest in sol.schedule.items():
            assert len(period_dest) <= 1, f"Block {bid} scheduled in multiple periods!"


# ─────────────────────────────────────────────────────────────────────────────
# PCPSP Sliding Window tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSlidingWindowSolver:
    def test_returns_solution(self, pcpsp_instance):
        sol = SlidingWindowSolver(pcpsp_instance, window_size=2).solve()
        assert sol is not None

    def test_feasible(self, pcpsp_instance):
        sol = SlidingWindowSolver(pcpsp_instance, window_size=2).solve()
        assert sol.is_feasible


# ─────────────────────────────────────────────────────────────────────────────
# Local Search tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLocalSearchSolver:
    def test_improves_or_matches_greedy(self, pcpsp_instance):
        greedy_sol = GreedySolver(pcpsp_instance).solve()
        ls_sol = LocalSearchSolver(
            pcpsp_instance,
            initial_solution=greedy_sol,
            n_iterations=100,
        ).solve()
        # LS should find at least as good as greedy (or close)
        assert ls_sol.objective_value >= greedy_sol.objective_value - 1e-6

    def test_schedule_feasibility_after_ls(self, pcpsp_instance):
        init = GreedySolver(pcpsp_instance).solve()
        ls_sol = LocalSearchSolver(pcpsp_instance, initial_solution=init,
                                   n_iterations=50).solve()
        feasible, _ = check_schedule_feasibility(pcpsp_instance.block_model, ls_sol.schedule)
        assert feasible


# ─────────────────────────────────────────────────────────────────────────────
# Utility tests
# ─────────────────────────────────────────────────────────────────────────────

class TestUtils:
    def test_npv_computation(self):
        from src.utils.npv import compute_npv, discount_factors_array
        schedule = {1: {0: "mill"}, 2: {1: "mill"}}
        block_vals = {1: 100.0, 2: 50.0}
        disc = discount_factors_array(0.10, 3)
        npv = compute_npv(schedule, block_vals, 0.10, 3)
        expected = 100.0 * disc[0] + 50.0 * disc[1]
        assert abs(npv - expected) < 1e-9

    def test_discount_factors_decreasing(self):
        from src.utils.npv import discount_factors_array
        disc = discount_factors_array(0.10, 5)
        for i in range(len(disc) - 1):
            assert disc[i] > disc[i + 1]

    def test_solution_comparison(self):
        from src.utils.metrics import compare_solutions
        from src.solvers.base_solver import Solution
        s1 = Solution(status="optimal", objective_value=1000.0,
                      solver_name="A", runtime_seconds=1.0)
        s2 = Solution(status="feasible", objective_value=900.0,
                      solver_name="B", runtime_seconds=0.5)
        comp = compare_solutions([s1, s2])
        assert comp["best_objective"] == 1000.0
        assert comp["results"][0]["solver"] == "A"
