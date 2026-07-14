#!/usr/bin/env python3
"""
Quick demo: run one trial of each planner on a small grid and print metrics.

Usage:
    python run_demo.py

This does NOT require running run_benchmark.py first.
Intended for quickly verifying the installation works end-to-end.
"""

import random

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot
from fleet_router.milestone1.simulation import Simulation
from fleet_router.milestone1.task_generator import TaskGenerator
from fleet_router.milestone2.naive_planner import NaivePlanner
from fleet_router.milestone5.congestion_planner import CongestionAwarePlanner

SEED = 7
GRID_SIZE = 20
N_ROBOTS = 10
N_TASKS = 30
MAX_STEPS = 300


def _build(seed):
    rng = random.Random(seed)
    grid = Grid(size=GRID_SIZE, obstacle_fraction=0.12, rng=rng)
    free = grid.free_cells()
    task_rng = random.Random(seed + 1000)
    task_gen = TaskGenerator(free_cells=free, n_tasks=N_TASKS,
                             batch_interval=5, batch_size=3, rng=task_rng)
    robot_rng = random.Random(seed + 2000)
    positions = robot_rng.sample(free, N_ROBOTS)
    robots = [Robot(robot_id=i, position=positions[i], priority=i)
              for i in range(N_ROBOTS)]
    return grid, task_gen, robots


def run_baseline(seed):
    grid, task_gen, robots = _build(seed)
    planner = NaivePlanner(grid)
    sim = Simulation(grid, robots, task_gen, planner, max_steps=MAX_STEPS)
    return sim.run()


def run_coordinated(seed):
    grid, task_gen, robots = _build(seed)
    planner = CongestionAwarePlanner(grid=grid, n_robots=N_ROBOTS)

    class CSim(Simulation):
        def _move_robots(self):
            super()._move_robots()
            planner.update_congestion(self.robots)

    sim = CSim(grid, robots, task_gen, planner, max_steps=MAX_STEPS)
    return sim.run()


if __name__ == "__main__":
    print(f"Fleet Router Demo — seed={SEED}, grid={GRID_SIZE}×{GRID_SIZE}, "
          f"robots={N_ROBOTS}, tasks={N_TASKS}\n")

    print("Running baseline planner...")
    m_b = run_baseline(SEED)

    print("Running coordinated planner...")
    m_c = run_coordinated(SEED)

    print("\n" + "=" * 60)
    print(f"{'Metric':<30} {'Baseline':>12} {'Coordinated':>14}")
    print("-" * 60)
    for key in ("total_steps", "tasks_completed", "total_collisions",
                "avg_completion_time", "throughput_per_100",
                "avg_planner_latency_ms"):
        print(f"{key:<30} {m_b.to_dict()[key]:>12} {m_c.to_dict()[key]:>14}")
    print("=" * 60)
