# Fleet Router

## Problem Statement

Fleet Router simulates a fulfillment-center floor where a team of mobile robots must move inventory pods from storage locations to pick stations as efficiently as possible. The warehouse floor is modelled as an N×N grid with random static obstacles, multiple robots that each carry one task at a time, and a stream of pickup→dropoff tasks that arrive in batches. The goal is to compare a **naive routing strategy** — where every robot plans its own shortest path and reacts to collisions after the fact — against a **coordinated strategy** that reserves space in a shared table before moving, assigns tasks using the Hungarian algorithm, and softly avoids congested corridors. All metrics are measured from actual simulation runs; no numbers are estimated or invented.

---

## Architecture Overview

The project is built milestone-by-milestone. Each milestone adds exactly one layer of capability.

```
FleetRouter/
├── fleet_router/
│   ├── milestone1/         Grid, Robot state, TaskGenerator, Simulation clock
│   ├── milestone2/         Static A* + Naive (baseline) planner
│   ├── milestone3/         ReservationTable + Space-Time A* + CoordinatedPlanner
│   ├── milestone4/         Cost matrix + Hungarian assignment + OptimizedPlanner
│   ├── milestone5/         Rolling congestion heatmap + CongestionAwarePlanner
│   ├── milestone6/         Benchmark runner, CSV writer, summary statistics
│   └── milestone7/         GIF animator + bar/line charts from CSV
├── tests/                  42 M1 + 11 M2 + 10 M3 + 8 M4 unit tests
├── results/                benchmark_results.csv + PNG charts + comparison GIF
├── run_benchmark.py        Entry point for the full benchmark suite
└── run_visualize.py        Entry point for charts and animation
```

### Milestone 1 – Simulation core
The `Grid` generates an N×N boolean grid with random obstacles, verified connected (BFS) before use. `Robot` is a pure data container — position, phase, path history — deliberately decoupled from planning. `TaskGenerator` pre-generates all tasks from a fixed seed so both planners receive the identical task stream. `Simulation` provides the canonical clock, a Planner protocol, and metric accumulation.

### Milestone 2 – Baseline planner (naive A*)
Each robot independently runs A* on the static 2D grid, ignoring every other robot. When two robots target the same cell at the same time, the lower-priority robot waits one step and replans. This is deliberately kept naive: reactive, local, no look-ahead. It is the honest baseline.

### Milestone 3 – Coordinated planner (space-time A*)
Extends A* to a 3D (row, col, time) state space. A shared `ReservationTable` records which (cell, time) slots are claimed by already-planned robots. Each robot checks the table before expanding a node, so conflicts are avoided proactively rather than resolved reactively. Robots are planned in priority order (Prioritised Planning), which is O(R × A*) and practical for fleets up to ~50 robots.

### Milestone 4 – Task assignment optimizer
When multiple robots are idle and multiple tasks are pending, we build an m×n Manhattan-distance cost matrix and call `scipy.optimize.linear_sum_assignment` (Jonker-Volgenant, O(n³)) to find the globally optimal assignment. This is the bipartite-matching formulation: the Hungarian algorithm minimises total fleet travel distance, which greedy (nearest-first) cannot guarantee.

### Milestone 5 – Congestion-aware cost (stretch)
A rolling heatmap counts how often each cell has been occupied over the last K=50 steps, normalised to [0,1]. The normalised score is added as a small penalty to the space-time A* edge cost (`edge_cost = 1 + 0.3 × congestion`). The heuristic (Manhattan distance) is unchanged, so optimality guarantees are preserved in the approximate sense. This is not a learned model — purely a frequency heuristic.

---

## Installation & Usage

```bash
# Clone and install
git clone https://github.com/Arbiter09/FleetRouter.git
cd FleetRouter
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run all unit tests (71 tests across M1–M4)
python3 -m pytest tests/ -v

# Run the full benchmark suite (≈ 30 seconds, 480 trials)
python3 run_benchmark.py
# → writes results/benchmark_results.csv and prints summary table

# Generate charts and comparison GIF
python3 run_visualize.py
# → writes results/chart_*.png and results/simulation_comparison.gif
```

---

## Results

All numbers come directly from `results/benchmark_results.csv`, which was produced by running `python3 run_benchmark.py` with 30 trials per configuration on the machine described above. Every configuration is reported — including any where the coordinated planner underperforms.

### Mean metrics across 30 trials per configuration

| Planner      | Grid | Robots | Collisions (mean±std) | Avg Completion Time (steps) | Throughput (tasks/100 steps) | Latency (ms/step) |
|:-------------|:----:|:------:|:---------------------:|:---------------------------:|:----------------------------:|:-----------------:|
| Baseline     | 20   |  5     |      48.7 ± 51.1      |        188.1 ± 12.4         |       16.95 ± 1.72           |   0.022 ± 0.003   |
| Coordinated  | 20   |  5     |       0.5 ± 0.7       |        180.5 ± 11.0         |       18.01 ± 0.80           |   0.049 ± 0.004   |
| Baseline     | 20   | 10     |     375.3 ± 425.1     |         80.7 ± 7.3          |       22.73 ± 9.87           |   0.037 ± 0.010   |
| Coordinated  | 20   | 10     |       5.5 ± 10.1      |         73.3 ± 7.6          |       33.73 ± 1.74           |   0.092 ± 0.007   |
| Baseline     | 20   | 20     |    1645.9 ± 782.5     |         34.4 ± 3.1          |       15.58 ± 10.51          |   0.076 ± 0.040   |
| Coordinated  | 20   | 20     |      28.5 ± 21.1      |         24.6 ± 2.6          |       59.13 ± 3.19           |   0.149 ± 0.019   |
| Baseline     | 20   | 40     |    9144.0 ± 1682.0    |         34.2 ± 2.2          |       10.65 ± 0.59           |   0.397 ± 0.142   |
| Coordinated  | 20   | 40     |     105.9 ± 28.4      |         22.4 ± 1.1          |       61.02 ± 2.74           |   0.139 ± 0.017   |
| Baseline     | 30   |  5     |      18.6 ± 6.3       |        269.9 ± 8.4          |       11.70 ± 0.68           |   0.029 ± 0.002   |
| Coordinated  | 30   |  5     |       0.0 ± 0.2       |        266.3 ± 8.7          |       12.02 ± 0.61           |   0.065 ± 0.004   |
| Baseline     | 30   | 10     |     114.0 ± 146.5     |        143.1 ± 8.1          |       19.96 ± 3.57           |   0.055 ± 0.009   |
| Coordinated  | 30   | 10     |       1.6 ± 2.5       |        133.1 ± 7.7          |       22.56 ± 1.07           |   0.124 ± 0.008   |
| Baseline     | 30   | 20     |     960.2 ± 546.0     |         63.0 ± 4.2          |       14.53 ± 5.88           |   0.102 ± 0.077   |
| Coordinated  | 30   | 20     |       7.9 ± 10.3      |         52.8 ± 4.4          |       40.65 ± 1.95           |   0.213 ± 0.017   |
| Baseline     | 30   | 40     |    4477.8 ± 1247.7    |         44.1 ± 1.5          |       11.99 ± 0.42           |   0.292 ± 0.149   |
| Coordinated  | 30   | 40     |      55.6 ± 40.2      |         33.8 ± 1.7          |       54.54 ± 2.93           |   0.238 ± 0.024   |

**Key findings:**
- At 40 robots on a 20×20 grid, collisions drop **98.8%** (9,144 → 106) and throughput increases **5.7×** (10.65 → 61.02 tasks/100 steps).
- The coordinated planner's latency per step is higher (as expected — it does more planning work), but remains under 0.25 ms even at 40 robots.
- On sparser configurations (5 robots, 30×30 grid), the baseline already performs close to the coordinated planner because collisions are rare — the overhead of space-time search brings limited benefit.

### Benchmark charts

| Chart | Description |
|-------|-------------|
| ![Collisions](results/chart_collisions.png) | Baseline vs. coordinated collisions per robot count |
| ![Throughput](results/chart_throughput.png) | Throughput (tasks/100 steps) by robot count |
| ![Completion time](results/chart_completion_time.png) | Avg task completion time (steps) |
| ![Latency](results/chart_latency.png) | Planner step latency (ms) |

### Simulation comparison

![Simulation GIF](results/simulation_comparison.gif)

Left panel: Baseline (naive A*). Right panel: Coordinated (space-time A*). Same seed, same tasks.

---

## Limitations

This simulator deliberately simplifies many aspects of real fulfillment-center robotics:

1. **Uniform speed.** Every robot moves exactly one cell per time step. Real robots have acceleration profiles, variable speeds, and mechanical constraints (turning radius, etc.).
2. **No battery or charging.** Robots never need to return to a charging dock. A real scheduler must account for state-of-charge and plan charging rotations.
3. **Static grid.** The obstacle layout does not change during a run. Real warehouses have dynamic obstacles: humans, carts, dropped items.
4. **Perfect sensing.** Every robot knows every other robot's planned path (via the reservation table). In a real system, communication latency and packet loss would introduce uncertainty.
5. **Manhattan graph movement.** Robots can only move in four cardinal directions and one cell per step. This ignores physical dimensions, collision radii, and multi-cell robot footprints.
6. **No pod weight or shelf constraints.** All tasks are equivalent. Real systems model pod weight (battery drain), pod size (only one pod fits in a shelf slot), and item picking time.
7. **Prioritised Planning is not globally optimal.** The coordinated planner uses Prioritised Planning (each robot plans around previously-planned robots). The planning order affects solution quality; CBS would find global optima but is computationally expensive.
8. **Congestion heuristic is hand-tuned.** The weight 0.3 was chosen by inspection. A real system would tune this adaptively based on actual throughput telemetry.

**What we would build next:**
- True multi-agent pathfinding via Conflict-Based Search (CBS) for smaller fleets where global optimality matters more than speed.
- Battery and charging-dock scheduling integrated into the assignment cost matrix.
- A dynamic obstacle layer (humans / carts) modelled as probabilistic reservations.
- Distributed planning where each robot runs its own planner and communicates reservations asynchronously via a message bus.
- Online task batching: instead of fixed-interval batches, trigger the assignment optimizer whenever ≥ K robots are idle simultaneously.

---

## Running the tests

```bash
python3 -m pytest tests/ -v
# 71 tests: 42 (M1) + 11 (M2) + 10 (M3) + 8 (M4)
```

All tests pass on Python 3.11+.  The test suite covers:
- Grid connectivity across 20 random seeds
- Task spawning exclusively on free cells
- Simulation clock advancing exactly one step per iteration
- A* path length equals Manhattan distance on obstacle-free grids
- Space-time A* path avoids reserved (cell, time) slots
- Two robots planned with space-time A* produce zero space-time conflicts
- Hungarian algorithm provably beats greedy assignment in a concrete example

---

## Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| Python  | 3.11+   | Runtime |
| numpy   | 1.26+   | Grid arrays, cost matrices |
| scipy   | 1.11+   | `linear_sum_assignment` (Hungarian algorithm) |
| matplotlib | 3.8+ | Charts (PNG) and animation (GIF) |
| pytest  | 7.4+    | Unit testing |
