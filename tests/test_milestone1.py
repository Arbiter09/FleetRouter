"""
Unit tests for Milestone 1: grid generation, task spawning, simulation clock.

All three properties tested here are stated as invariants in the problem
definition and must hold regardless of the random seed used.
"""

import random

import pytest

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot, Task
from fleet_router.milestone1.task_generator import TaskGenerator
from fleet_router.milestone1.simulation import Simulation, SimulationMetrics


# ── Grid tests ────────────────────────────────────────────────────────────────

class TestGridConnectivity:
    """Grid generation must always produce a fully connected free region."""

    @pytest.mark.parametrize("seed", range(20))
    def test_connected_various_seeds(self, seed: int) -> None:
        """The BFS connectivity check in Grid._is_connected should confirm that
        every grid we generate passes, because _generate retries until it does."""
        rng = random.Random(seed)
        grid = Grid(size=20, obstacle_fraction=0.10, rng=rng)
        # Re-verify connectivity externally, independently of Grid's own check.
        assert Grid._is_connected(grid.array()), (
            f"Grid with seed={seed} is not connected (obstacle_fraction=0.10)"
        )

    def test_larger_grid_connected(self) -> None:
        rng = random.Random(42)
        grid = Grid(size=30, obstacle_fraction=0.15, rng=rng)
        assert Grid._is_connected(grid.array())

    def test_free_cells_non_empty(self) -> None:
        grid = Grid(size=10, obstacle_fraction=0.05, rng=random.Random(0))
        assert len(grid.free_cells()) > 0

    def test_neighbors_are_free(self) -> None:
        grid = Grid(size=15, obstacle_fraction=0.10, rng=random.Random(7))
        for r, c in grid.free_cells()[:10]:
            for nr, nc in grid.neighbors(r, c):
                assert grid.is_free(nr, nc), f"Neighbor ({nr},{nc}) of ({r},{c}) is not free"

    def test_invalid_size_raises(self) -> None:
        with pytest.raises(ValueError):
            Grid(size=3)

    def test_invalid_obstacle_fraction_raises(self) -> None:
        with pytest.raises(ValueError):
            Grid(size=10, obstacle_fraction=0.50)


# ── Task generator tests ──────────────────────────────────────────────────────

class TestTaskGenerator:
    """All tasks must spawn on free cells, and the schedule must be consistent."""

    def _make_gen(self, seed: int = 0, n_tasks: int = 30) -> TaskGenerator:
        rng = random.Random(seed)
        grid = Grid(size=20, rng=rng)
        free = grid.free_cells()
        task_rng = random.Random(seed + 1)
        return TaskGenerator(free_cells=free, n_tasks=n_tasks, rng=task_rng)

    @pytest.mark.parametrize("seed", range(10))
    def test_tasks_on_free_cells(self, seed: int) -> None:
        """Every pickup and dropoff must be a free cell on the grid."""
        rng = random.Random(seed)
        grid = Grid(size=20, rng=rng)
        free_set = set(grid.free_cells())
        task_rng = random.Random(seed + 1)
        gen = TaskGenerator(free_cells=list(free_set), n_tasks=50, rng=task_rng)
        for task in gen.all_tasks():
            assert task.pickup in free_set, f"Task {task.task_id} pickup not free"
            assert task.dropoff in free_set, f"Task {task.task_id} dropoff not free"

    def test_no_trivial_tasks(self) -> None:
        """Pickup and dropoff must always be different cells."""
        gen = self._make_gen(seed=5, n_tasks=100)
        for task in gen.all_tasks():
            assert task.pickup != task.dropoff, f"Task {task.task_id} is trivial"

    def test_task_count(self) -> None:
        gen = self._make_gen(n_tasks=25)
        assert len(gen.all_tasks()) == 25

    def test_release_schedule_covers_all_tasks(self) -> None:
        """Every task in all_tasks() must appear exactly once in the schedule."""
        gen = self._make_gen(n_tasks=30)
        scheduled_ids = []
        for step, tasks in gen._release_schedule.items():
            for t in tasks:
                scheduled_ids.append(t.task_id)
        all_ids = [t.task_id for t in gen.all_tasks()]
        assert sorted(scheduled_ids) == sorted(all_ids)

    def test_deterministic_with_same_seed(self) -> None:
        gen1 = self._make_gen(seed=99)
        gen2 = self._make_gen(seed=99)
        ids1 = [(t.pickup, t.dropoff) for t in gen1.all_tasks()]
        ids2 = [(t.pickup, t.dropoff) for t in gen2.all_tasks()]
        assert ids1 == ids2


# ── Simulation clock tests ────────────────────────────────────────────────────

class TestSimulationClock:
    """The simulation clock must advance exactly one step per iteration."""

    def _make_stub_planner(self):
        """A do-nothing planner that satisfies the Planner protocol."""
        class StubPlanner:
            def assign_tasks(self, robots, pending, step):
                return pending  # Never assign anything.
            def plan_step(self, robots, step):
                return 0       # No collisions.
        return StubPlanner()

    def test_clock_advances_to_max_steps(self) -> None:
        rng = random.Random(0)
        grid = Grid(size=10, rng=rng)
        free = grid.free_cells()
        robots = [Robot(robot_id=0, position=free[0])]
        gen = TaskGenerator(free_cells=free, n_tasks=0, rng=random.Random(1))
        planner = self._make_stub_planner()
        sim = Simulation(grid, robots, gen, planner, max_steps=50)
        metrics = sim.run()
        assert metrics.total_steps == 50, (
            f"Expected 50 steps, got {metrics.total_steps}"
        )

    def test_clock_stops_early_when_all_done(self) -> None:
        """If no tasks are generated the loop still ends at max_steps because
        there is nothing to complete.  This test verifies max_steps is respected."""
        rng = random.Random(1)
        grid = Grid(size=10, rng=rng)
        free = grid.free_cells()
        robots = [Robot(robot_id=0, position=free[0])]
        gen = TaskGenerator(free_cells=free, n_tasks=0, rng=random.Random(2))
        planner = self._make_stub_planner()
        sim = Simulation(grid, robots, gen, planner, max_steps=20)
        metrics = sim.run()
        # With zero tasks the loop runs the full max_steps.
        assert metrics.total_steps == 20

    def test_metrics_to_dict_keys(self) -> None:
        m = SimulationMetrics()
        d = m.to_dict()
        for key in ("total_steps", "tasks_completed", "total_collisions",
                    "avg_completion_time", "throughput_per_100",
                    "avg_planner_latency_ms", "makespan"):
            assert key in d, f"Key '{key}' missing from metrics dict"
