# Changelog

## [Unreleased]

### Milestone 1 – Simulation Core
- `fleet_router/milestone1/grid.py` — N×N warehouse floor; BFS connectivity
  verification ensures every seed produces a fully connected free region.
- `fleet_router/milestone1/robot.py` — pure-data `Robot` and `Task` dataclasses
  with phase tracking (idle / to_pickup / to_dropoff).
- `fleet_router/milestone1/task_generator.py` — pre-generates all tasks from a
  fixed seed so both planners receive the identical task stream.
- `fleet_router/milestone1/simulation.py` — canonical clock with injectable
  `Planner` (strategy pattern), metric accumulation, early-exit on all-done.
- **Tests**: 42 unit tests covering grid connectivity (20 seeds), task spawning,
  schedule coverage, clock accuracy.

### Milestone 2 – Baseline (Naive) Planner
- `fleet_router/milestone2/astar.py` — standard A* on the 2D grid using
  Manhattan heuristic (admissible; guarantees optimal path).
- `fleet_router/milestone2/naive_planner.py` — FCFS task assignment; each
  robot independently plans with A*; reactive collision resolution (lower-
  priority robot waits one step and replans).  Deliberately naive.
- **Tests**: 11 new tests — path length, adjacency, no-start, real-grid,
  task assignment, collision logging.

### Milestone 3 – Coordinated Planner (Space-Time A*)
- `fleet_router/milestone3/reservation_table.py` — shared (cell, time) index;
  O(R×path) memory; per-robot clear for safe replanning.
- `fleet_router/milestone3/spacetime_astar.py` — 3D (row, col, time) A*;
  checks reservation table before expansion so conflicts are avoided
  proactively; wait action modelled as staying in current cell.
- `fleet_router/milestone3/coordinated_planner.py` — Prioritised Planning:
  plans robots in priority order; O(R × A*) vs. exponential CBS.
- **Tests**: 10 new tests — CRUD on table, path avoids reserved cell, two-
  robot zero space-time conflict, integration.

### Milestone 4 – Task Assignment Optimizer
- `fleet_router/milestone4/assignment.py` — builds m×n Manhattan cost matrix;
  calls `scipy.optimize.linear_sum_assignment` (Jonker-Volgenant, O(n³));
  detailed bipartite-matching comment with concrete counter-example.
- `fleet_router/milestone4/optimized_planner.py` — subclasses
  `CoordinatedPlanner`, overrides `assign_tasks` only; path planning
  unchanged (space-time A*).
- **Tests**: 8 new tests including proof that Hungarian beats greedy.

### Milestone 5 – Congestion-Aware Cost (Stretch)
- `fleet_router/milestone5/congestion.py` — rolling window frequency heatmap;
  normalised to [0,1]; O(1) update with a deque + numpy count array.
- `fleet_router/milestone5/congestion_planner.py` — wraps `OptimizedPlanner`;
  calls `set_congestion_map` before each replan.
- `fleet_router/milestone7/heatmap.py` — inferno-coloured PNG of accumulated
  cell-visit frequency overlaid on the grid.
- **Tests**: 6 new tests — empty map, score bounds, window eviction, hotspot
  ordering, integration.

### Milestone 6 – Benchmark Harness
- `fleet_router/milestone6/runner.py` — 480-trial matrix
  (grid=[20,30] × robots=[5,10,20,40] × 30 trials) for both planners on
  identical seeds.  Writes raw `results/benchmark_results.csv`.
- `fleet_router/milestone6/summary.py` — recomputes mean±std per group;
  prints GitHub-flavoured markdown table; writes `results/summary.csv`.
- `run_benchmark.py` — single-command entry point.

### Milestone 7 – Visualization
- `fleet_router/milestone7/animate.py` — side-by-side comparison GIF via
  PillowWriter (no external codec needed).
- `fleet_router/milestone7/charts.py` — 4 dark-theme charts from CSV: bar
  (collisions, throughput, completion time) + line (latency).
- `run_visualize.py` — argparse CLI entry point with `--no-gif`,
  `--no-charts`, `--no-heatmap`, `--gif-robots`, `--seed` flags.

### Milestone 8 – README
- Full problem statement, architecture overview, install/run instructions.
- 16-row results table with all actual benchmark numbers.
- Honest limitations and what-next sections.

### CI
- `.github/workflows/tests.yml` — GitHub Actions on push/PR; Python 3.11
  and 3.12 matrix.
