"""
Milestone 7 – Congestion Heatmap Visualization
================================================
Renders the rolling congestion heatmap produced by Milestone 5 as a PNG,
overlaid on the warehouse grid.  Shows which corridors get hottest during a
run and helps validate that the congestion_weight parameter is actually
influencing robot paths.
"""

from __future__ import annotations

import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot
from fleet_router.milestone1.simulation import Simulation
from fleet_router.milestone1.task_generator import TaskGenerator
from fleet_router.milestone5.congestion import CongestionTracker
from fleet_router.milestone5.congestion_planner import CongestionAwarePlanner


def render_heatmap(
    seed: int = 42,
    grid_size: int = 20,
    n_robots: int = 15,
    max_steps: int = 200,
    output_path: str = "results/heatmap.png",
) -> str:
    """Run a coordinated simulation and save the accumulated heatmap as PNG."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    rng = random.Random(seed)
    grid = Grid(size=grid_size, obstacle_fraction=0.12, rng=rng)
    free = grid.free_cells()

    task_gen = TaskGenerator(
        free_cells=free, n_tasks=60, batch_interval=4,
        batch_size=4, rng=random.Random(seed + 999)
    )
    robot_rng = random.Random(seed + 1999)
    positions = robot_rng.sample(free, n_robots)
    robots = [Robot(robot_id=i, position=positions[i], priority=i)
              for i in range(n_robots)]

    # Accumulate full-run heatmap (no rolling window limit — use a large window).
    tracker = CongestionTracker(grid_size=grid_size, window=max_steps + 1,
                                n_robots=n_robots)
    planner = CongestionAwarePlanner(grid=grid, n_robots=n_robots,
                                     window=50, congestion_weight=0.3)

    class HeatSim(Simulation):
        def _move_robots(self):
            super()._move_robots()
            tracker.record_step([r.position for r in self.robots])
            planner.update_congestion(self.robots)

    sim = HeatSim(grid, robots, task_gen, planner, max_steps=max_steps)
    sim.run()

    # Build heatmap array.
    heat = np.zeros((grid_size, grid_size), dtype=float)
    cmap_data = tracker.congestion_map()
    for (r, c), val in cmap_data.items():
        heat[r, c] = val

    # Mask obstacles.
    obstacle_mask = ~grid.array()

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#0d0d1a")

    # Background: free vs obstacle.
    bg = np.zeros((grid_size, grid_size, 3))
    bg[obstacle_mask] = [0.1, 0.1, 0.1]
    ax.imshow(bg, origin="upper", aspect="equal",
              extent=(-0.5, grid_size - 0.5, grid_size - 0.5, -0.5))

    # Heatmap overlay (only on free cells).
    heat_masked = np.ma.masked_where(obstacle_mask, heat)
    im = ax.imshow(heat_masked, cmap="inferno", vmin=0, vmax=1,
                   origin="upper", aspect="equal", alpha=0.85,
                   extent=(-0.5, grid_size - 0.5, grid_size - 0.5, -0.5))

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Congestion Score", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    ax.set_title(
        f"Congestion Heatmap — {n_robots} robots, {grid_size}×{grid_size} grid, "
        f"{max_steps} steps",
        color="white", pad=10,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)

    plt.savefig(output_path, dpi=120, bbox_inches="tight",
                facecolor="#1a1a2e")
    plt.close(fig)
    print(f"Heatmap saved to {output_path}")
    return output_path
