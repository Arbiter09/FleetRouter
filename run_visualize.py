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
import argparse

from fleet_router.milestone7.animate import render_comparison_frames
from fleet_router.milestone7.charts import generate_all_charts
from fleet_router.milestone7.heatmap import render_heatmap

CSV_PATH = "results/benchmark_results.csv"


def main():
    parser = argparse.ArgumentParser(
        description="Generate Fleet Router visualizations."
    )
    parser.add_argument("--no-gif", action="store_true",
                        help="Skip GIF generation (faster).")
    parser.add_argument("--no-charts", action="store_true",
                        help="Skip benchmark charts (requires CSV).")
    parser.add_argument("--no-heatmap", action="store_true",
                        help="Skip congestion heatmap.")
    parser.add_argument("--gif-robots", type=int, default=10,
                        help="Number of robots for the comparison GIF (default 10).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for GIF and heatmap (default 42).")
    args = parser.parse_args()

    if not args.no_gif:
        print("=== Generating simulation comparison GIF ===")
        gif = render_comparison_frames(
            seed=args.seed, grid_size=20, n_robots=args.gif_robots,
            max_steps=120, n_frames=60,
        )
        print(f"GIF: {gif}\n")

    if not args.no_charts:
        if not os.path.exists(CSV_PATH):
            print(f"WARNING: {CSV_PATH} not found.  Run 'python run_benchmark.py' first.")
        else:
            print("=== Generating benchmark charts ===")
            paths = generate_all_charts(CSV_PATH)
            for p in paths:
                print(f"  {p}")
            print()

    if not args.no_heatmap:
        print("=== Generating congestion heatmap ===")
        hm = render_heatmap(seed=args.seed, grid_size=20, n_robots=15, max_steps=200)
        print(f"Heatmap: {hm}\n")

    print("Done.")


if __name__ == "__main__":
    main()
