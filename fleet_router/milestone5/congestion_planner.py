"""
Milestone 5 – Congestion-Aware Planner
========================================
Wraps OptimizedPlanner and feeds the rolling congestion heatmap into the
space-time A* cost function on every replanning call.
"""

from __future__ import annotations

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot
from fleet_router.milestone4.optimized_planner import OptimizedPlanner
from fleet_router.milestone5.congestion import CongestionTracker


class CongestionAwarePlanner(OptimizedPlanner):
    """
    Full planner: Hungarian assignment + space-time A* + congestion heuristic.

    After each simulation step the caller must invoke update_congestion() so
    the heatmap reflects the latest robot positions.
    """

    def __init__(
        self,
        grid: Grid,
        n_robots: int,
        window: int = 50,
        congestion_weight: float = 0.3,
        max_time_horizon: int = 200,
    ) -> None:
        super().__init__(
            grid=grid,
            congestion_weight=congestion_weight,
            max_time_horizon=max_time_horizon,
        )
        self._tracker = CongestionTracker(
            grid_size=grid.size,
            window=window,
            n_robots=n_robots,
        )

    def update_congestion(self, robots: list[Robot]) -> None:
        """Record current positions and refresh the cost map for next replan."""
        self._tracker.record_step([r.position for r in robots])
        self.set_congestion_map(self._tracker.congestion_map())
