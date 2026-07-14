#!/usr/bin/env python3
"""
Entry point: generate all visualizations.

Usage:
    python run_visualize.py

Produces in results/:
    simulation_comparison.gif  — side-by-side baseline vs coordinated animation
    chart_collisions.png       — collision comparison bar charts
    chart_throughput.png       — throughput comparison bar charts
    chart_completion_time.png  — avg completion time bar charts
    chart_latency.png          — planner latency line charts

Requires results/benchmark_results.csv to exist (run run_benchmark.py first).
"""

import os

from fleet_router.milestone7.animate import render_comparison_frames
from fleet_router.milestone7.charts import generate_all_charts

CSV_PATH = "results/benchmark_results.csv"

if __name__ == "__main__":
    if not os.path.exists(CSV_PATH):
        print(f"ERROR: {CSV_PATH} not found.  Run 'python run_benchmark.py' first.")
        raise SystemExit(1)

    print("=== Generating simulation comparison GIF ===")
    gif = render_comparison_frames(seed=42, grid_size=20, n_robots=10,
                                   max_steps=120, n_frames=60)
    print(f"GIF: {gif}\n")

    print("=== Generating benchmark charts ===")
    paths = generate_all_charts(CSV_PATH)
    for p in paths:
        print(f"  {p}")
    print("\nDone.")
