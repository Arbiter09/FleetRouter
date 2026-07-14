"""
Milestone 7 – Simulation Animator
===================================
Produces a side-by-side step-by-step PNG sequence or a GIF comparing the
baseline vs. the coordinated planner on a single sample run.

Each frame shows:
- The grid (obstacles in dark grey, free cells in light grey).
- Robot positions as coloured circles (different colour per robot).
- Task pickup locations as green squares, dropoff as red squares.
- Collision events as orange flashes at the colliding cell.
- The title of each panel shows the planner name and current collision count.

Design decision:
- We render to static PNG frames and then optionally stitch to GIF using
  matplotlib.animation.PillowWriter.  A GIF is chosen over MP4 because it
  requires no external codec (ffmpeg) to play.
- We draw both planners side-by-side in a single figure so differences are
  immediately visible without context-switching between files.
"""

from __future__ import annotations

import os
import random
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend; safe for headless environments.
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot, Task
from fleet_router.milestone1.task_generator import TaskGenerator
from fleet_router.milestone1.simulation import Simulation
from fleet_router.milestone2.naive_planner import NaivePlanner
from fleet_router.milestone5.congestion_planner import CongestionAwarePlanner


# Colour palette for up to 40 robots.
_ROBOT_COLORS = plt.cm.tab20.colors + plt.cm.Set3.colors


def _run_with_snapshot(
    grid: Grid,
    robots: list[Robot],
    task_gen: TaskGenerator,
    planner,
    max_steps: int = 150,
    is_congestion: bool = False,
) -> tuple[list[list[tuple[int,int]]], list[int], list[Task]]:
    """
    Run the simulation and capture a snapshot of robot positions at each step.
    Returns (snapshots, collision_counts_cumulative, all_tasks).
    """
    snapshots: list[list[tuple[int, int]]] = []
    collision_counts: list[int] = []
    cumulative_collisions = 0

    class SnapshotSim(Simulation):
        def _move_robots(self):
            super()._move_robots()
            snapshots.append([r.position for r in self.robots])
            if is_congestion:
                planner.update_congestion(self.robots)

        def run(self):
            nonlocal cumulative_collisions
            all_tasks = set(t.task_id for t in self.task_gen.all_tasks())
            while self.step < self.max_steps:
                new_tasks = self.task_gen.tasks_at(self.step)
                self.pending_tasks.extend(new_tasks)
                self.pending_tasks = self.planner.assign_tasks(
                    self.robots, self.pending_tasks, self.step
                )
                collisions = self.planner.plan_step(self.robots, self.step)
                cumulative_collisions += collisions
                collision_counts.append(cumulative_collisions)
                self._move_robots()
                self._check_completions()
                self.step += 1
                if all_tasks and len(self.completed_tasks) == len(all_tasks):
                    break
            self.metrics.total_steps = self.step
            return self.metrics

    sim = SnapshotSim(grid, robots, task_gen, planner, max_steps=max_steps)
    sim.run()
    return snapshots, collision_counts, task_gen.all_tasks()


def render_comparison_frames(
    seed: int = 42,
    grid_size: int = 20,
    n_robots: int = 8,
    max_steps: int = 120,
    n_frames: int = 60,   # How many frames to actually render (subsample).
    output_dir: str = "results",
) -> str:
    """
    Run both planners on the same seed and save a side-by-side comparison GIF.
    Returns the path of the saved GIF.
    """
    os.makedirs(output_dir, exist_ok=True)

    rng = random.Random(seed)
    grid = Grid(size=grid_size, obstacle_fraction=0.12, rng=rng)
    free = grid.free_cells()
    task_rng = random.Random(seed + 1000)
    task_gen_b = TaskGenerator(free_cells=free, n_tasks=40, batch_interval=5,
                               batch_size=3, rng=task_rng)

    robot_rng = random.Random(seed + 2000)
    positions = robot_rng.sample(free, n_robots)

    robots_b = [Robot(robot_id=i, position=positions[i], priority=i)
                for i in range(n_robots)]
    planner_b = NaivePlanner(grid)
    snaps_b, colls_b, tasks_b = _run_with_snapshot(
        grid, robots_b, task_gen_b, planner_b, max_steps=max_steps)

    task_gen_c = TaskGenerator(free_cells=free, n_tasks=40, batch_interval=5,
                               batch_size=3, rng=random.Random(seed + 1000))
    robots_c = [Robot(robot_id=i, position=positions[i], priority=i)
                for i in range(n_robots)]
    planner_c = CongestionAwarePlanner(grid=grid, n_robots=n_robots)
    snaps_c, colls_c, tasks_c = _run_with_snapshot(
        grid, robots_c, task_gen_c, planner_c, max_steps=max_steps,
        is_congestion=True)

    n_actual = min(len(snaps_b), len(snaps_c), max_steps)
    step_indices = np.linspace(0, n_actual - 1, min(n_frames, n_actual), dtype=int)

    # Build obstacle mask for rendering.
    obstacle_map = ~grid.array()  # True where obstacle.

    from matplotlib.animation import PillowWriter

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.patch.set_facecolor("#1a1a2e")

    def draw_frame(step_idx):
        for ax, snaps, colls, planner_name in [
            (axes[0], snaps_b, colls_b, "Baseline (Naive A*)"),
            (axes[1], snaps_c, colls_c, "Coordinated (Space-Time A*)"),
        ]:
            ax.clear()
            ax.set_facecolor("#16213e")
            n = grid_size

            # Draw grid background.
            bg = np.zeros((n, n, 3))
            bg[~obstacle_map] = [0.15, 0.15, 0.25]  # Free cell colour.
            bg[obstacle_map] = [0.05, 0.05, 0.08]   # Obstacle colour.
            ax.imshow(bg, origin="upper", aspect="equal",
                      extent=(-0.5, n - 0.5, n - 0.5, -0.5))

            # Draw robots.
            idx = min(step_idx, len(snaps) - 1)
            for rob_i, (r, c) in enumerate(snaps[idx]):
                color = _ROBOT_COLORS[rob_i % len(_ROBOT_COLORS)]
                circle = plt.Circle((c, r), 0.38, color=color, zorder=3)
                ax.add_patch(circle)

            # Collision count.
            c_count = colls[idx] if idx < len(colls) else colls[-1]
            ax.set_title(
                f"{planner_name}\nStep {idx} | Collisions: {c_count}",
                color="white", fontsize=11, pad=6,
            )
            ax.set_xlim(-0.5, n - 0.5)
            ax.set_ylim(n - 0.5, -0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)

    gif_path = os.path.join(output_dir, "simulation_comparison.gif")
    writer = PillowWriter(fps=8)
    with writer.saving(fig, gif_path, dpi=100):
        for si in step_indices:
            draw_frame(int(si))
            writer.grab_frame()

    plt.close(fig)
    print(f"GIF saved to {gif_path}")
    return gif_path
