"""
Milestone 6 – Benchmark Runner
================================
Runs both planners (Baseline and Coordinated+Optimized) on identical random
seeds across a matrix of configurations and saves raw results to a CSV.

Configuration matrix:
    robot_counts  = [5, 10, 20, 40]
    grid_sizes    = [20, 30]
    trials_each   = 30

For each (grid_size, robot_count, trial_seed) pair:
  1. Build the grid and task generator from that seed.
  2. Run the BASELINE (NaivePlanner) simulation.
  3. Reset all robot positions and task states (same seed → same starting state).
  4. Run the COORDINATED (CongestionAwarePlanner) simulation.
  5. Record all metrics for both runs.

Result: a CSV with one row per (planner, grid_size, robot_count, seed) plus
summary stats computed across the 30 seeds per configuration.

Nothing is hand-picked.  If coordinated underperforms on some configurations
those rows appear verbatim in the CSV.
"""

from __future__ import annotations

import csv
import os
import random
import time
from dataclasses import dataclass, asdict
from typing import Literal

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot
from fleet_router.milestone1.simulation import Simulation
from fleet_router.milestone1.task_generator import TaskGenerator
from fleet_router.milestone2.naive_planner import NaivePlanner
from fleet_router.milestone5.congestion_planner import CongestionAwarePlanner


ROBOT_COUNTS = [5, 10, 20, 40]
GRID_SIZES = [20, 30]
N_TRIALS = 30
MAX_STEPS = 600
N_TASKS = 80
BATCH_INTERVAL = 5
BATCH_SIZE = 4


@dataclass
class TrialResult:
    planner: str           # "baseline" or "coordinated"
    grid_size: int
    n_robots: int
    seed: int
    total_steps: int
    tasks_completed: int
    total_collisions: int
    avg_completion_time: float
    throughput_per_100: float
    avg_planner_latency_ms: float
    makespan: int

    def to_dict(self) -> dict:
        return asdict(self)


def _build_grid(size: int, seed: int) -> Grid:
    rng = random.Random(seed)
    return Grid(size=size, obstacle_fraction=0.12, rng=rng)


def _build_task_gen(grid: Grid, seed: int) -> TaskGenerator:
    task_rng = random.Random(seed + 1000)
    return TaskGenerator(
        free_cells=grid.free_cells(),
        n_tasks=N_TASKS,
        batch_interval=BATCH_INTERVAL,
        batch_size=BATCH_SIZE,
        rng=task_rng,
    )


def _build_robots(grid: Grid, n: int, seed: int) -> list[Robot]:
    robot_rng = random.Random(seed + 2000)
    free = grid.free_cells()
    positions = robot_rng.sample(free, min(n, len(free)))
    return [
        Robot(robot_id=i, position=positions[i], priority=i)
        for i in range(len(positions))
    ]


def run_trial_baseline(
    grid: Grid,
    robots: list[Robot],
    task_gen: TaskGenerator,
) -> TrialResult:
    planner = NaivePlanner(grid)
    sim = Simulation(grid, robots, task_gen, planner, max_steps=MAX_STEPS)
    m = sim.run()
    return TrialResult(
        planner="baseline",
        grid_size=grid.size,
        n_robots=len(robots),
        seed=-1,  # Filled in by caller.
        **m.to_dict(),
    )


def run_trial_coordinated(
    grid: Grid,
    robots: list[Robot],
    task_gen: TaskGenerator,
) -> TrialResult:
    planner = CongestionAwarePlanner(
        grid=grid,
        n_robots=len(robots),
        window=50,
        congestion_weight=0.3,
        max_time_horizon=min(150, MAX_STEPS),
    )

    # Wrap Simulation to call update_congestion after each move step.
    class CongestionSim(Simulation):
        def _move_robots(self):
            super()._move_robots()
            planner.update_congestion(self.robots)

    sim = CongestionSim(grid, robots, task_gen, planner, max_steps=MAX_STEPS)
    m = sim.run()
    return TrialResult(
        planner="coordinated",
        grid_size=grid.size,
        n_robots=len(robots),
        seed=-1,
        **m.to_dict(),
    )


def run_benchmark(output_dir: str = "results") -> str:
    """
    Run the full benchmark matrix.  Returns the path of the written CSV.
    """
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "benchmark_results.csv")

    results: list[TrialResult] = []
    total_configs = len(GRID_SIZES) * len(ROBOT_COUNTS) * N_TRIALS
    done = 0

    for grid_size in GRID_SIZES:
        for n_robots in ROBOT_COUNTS:
            for trial in range(N_TRIALS):
                seed = trial * 137 + n_robots * 17 + grid_size * 3
                done += 1
                print(
                    f"[{done}/{total_configs * 2}] "
                    f"grid={grid_size} robots={n_robots} seed={seed} → baseline"
                )

                grid = _build_grid(grid_size, seed)
                task_gen = _build_task_gen(grid, seed)

                # --- Baseline ---
                robots_b = _build_robots(grid, n_robots, seed)
                r_base = run_trial_baseline(grid, robots_b, task_gen)
                r_base.seed = seed
                results.append(r_base)

                done += 1
                print(
                    f"[{done}/{total_configs * 2}] "
                    f"grid={grid_size} robots={n_robots} seed={seed} → coordinated"
                )

                # --- Coordinated (same grid + task_gen, fresh robots) ---
                robots_c = _build_robots(grid, n_robots, seed)
                # Rebuild task_gen so completion state is reset.
                task_gen2 = _build_task_gen(grid, seed)
                r_coord = run_trial_coordinated(grid, robots_c, task_gen2)
                r_coord.seed = seed
                results.append(r_coord)

    # Write CSV.
    fieldnames = list(results[0].to_dict().keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r.to_dict())

    print(f"\nResults written to {csv_path}  ({len(results)} rows)")
    return csv_path


def compute_summary(csv_path: str) -> list[dict]:
    """
    Read the CSV and compute mean ± std per (planner, grid_size, n_robots).
    Returns a list of summary dicts (also printed to stdout).
    """
    import statistics

    rows: list[dict] = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    # Group rows.
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["planner"], int(row["grid_size"]), int(row["n_robots"]))
        groups.setdefault(key, []).append(row)

    summaries = []
    metric_cols = [
        "total_collisions", "avg_completion_time",
        "throughput_per_100", "avg_planner_latency_ms", "tasks_completed",
    ]
    for (planner, gs, nr), grp in sorted(groups.items()):
        s: dict = {"planner": planner, "grid_size": gs, "n_robots": nr, "n_trials": len(grp)}
        for col in metric_cols:
            vals = [float(r[col]) for r in grp]
            s[f"{col}_mean"] = round(statistics.mean(vals), 3)
            s[f"{col}_std"] = round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 3)
        summaries.append(s)

    return summaries


if __name__ == "__main__":
    csv_path = run_benchmark()
    summaries = compute_summary(csv_path)
    print("\n=== Summary ===")
    for s in summaries:
        print(s)
