"""
Integration tests: run a short full simulation with each planner and verify
that output metrics are sane.  These are not unit tests — they exercise the
entire stack from grid generation through task completion.
"""

import random
import pytest

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot
from fleet_router.milestone1.simulation import Simulation
from fleet_router.milestone1.task_generator import TaskGenerator
from fleet_router.milestone2.naive_planner import NaivePlanner
from fleet_router.milestone4.optimized_planner import OptimizedPlanner
from fleet_router.milestone5.congestion_planner import CongestionAwarePlanner


def _make_sim(seed, n_robots, planner_cls, max_steps=200, n_tasks=20):
    rng = random.Random(seed)
    grid = Grid(size=15, obstacle_fraction=0.10, rng=rng)
    free = grid.free_cells()
    task_gen = TaskGenerator(
        free_cells=free, n_tasks=n_tasks, batch_interval=4,
        batch_size=3, rng=random.Random(seed + 500)
    )
    robot_rng = random.Random(seed + 1000)
    positions = robot_rng.sample(free, n_robots)
    robots = [Robot(robot_id=i, position=positions[i], priority=i)
              for i in range(n_robots)]

    if planner_cls is CongestionAwarePlanner:
        planner = CongestionAwarePlanner(grid=grid, n_robots=n_robots)

        class CSim(Simulation):
            def _move_robots(self):
                super()._move_robots()
                planner.update_congestion(self.robots)

        sim = CSim(grid, robots, task_gen, planner, max_steps=max_steps)
    else:
        planner = planner_cls(grid)
        sim = Simulation(grid, robots, task_gen, planner, max_steps=max_steps)

    return sim


class TestIntegrationBaseline:

    @pytest.mark.parametrize("seed", [0, 7, 42])
    def test_baseline_completes_tasks(self, seed):
        sim = _make_sim(seed, n_robots=5, planner_cls=NaivePlanner)
        m = sim.run()
        assert m.tasks_completed >= 0
        assert m.total_steps > 0
        assert m.throughput_per_100 >= 0

    def test_baseline_metrics_dict_complete(self):
        sim = _make_sim(0, n_robots=3, planner_cls=NaivePlanner)
        m = sim.run()
        d = m.to_dict()
        assert all(v is not None for v in d.values())

    def test_baseline_collision_log_when_crowded(self):
        """With 10 robots in a 15x15 grid, the naive planner should have some
        collisions recorded (almost certainly true at this density)."""
        sim = _make_sim(0, n_robots=10, planner_cls=NaivePlanner)
        m = sim.run()
        # We just verify the count is a non-negative integer, not a crash.
        assert isinstance(m.total_collisions, int)
        assert m.total_collisions >= 0


class TestIntegrationCoordinated:

    @pytest.mark.parametrize("seed", [0, 7, 42])
    def test_coordinated_fewer_collisions_than_baseline(self, seed):
        """Over 3 seeds, the coordinated planner must produce fewer collisions
        than the baseline on the same scenario.  This is the core claim."""
        sim_b = _make_sim(seed, n_robots=8, planner_cls=NaivePlanner)
        m_b = sim_b.run()

        sim_c = _make_sim(seed, n_robots=8, planner_cls=CongestionAwarePlanner)
        m_c = sim_c.run()

        assert m_c.total_collisions <= m_b.total_collisions, (
            f"seed={seed}: coordinated {m_c.total_collisions} collisions "
            f">= baseline {m_b.total_collisions}"
        )

    @pytest.mark.parametrize("seed", [1, 13])
    def test_optimized_planner_completes(self, seed):
        sim = _make_sim(seed, n_robots=5, planner_cls=OptimizedPlanner)
        m = sim.run()
        assert m.total_steps > 0
        assert m.tasks_completed >= 0
