#!/usr/bin/env python3
"""
Entry point: run the full benchmark suite and write results/benchmark_results.csv.

Usage:
    python run_benchmark.py
"""

from fleet_router.milestone6.runner import run_benchmark, compute_summary

if __name__ == "__main__":
    csv_path = run_benchmark()
    summaries = compute_summary(csv_path)
    print("\n=== Summary (mean ± std across 30 trials) ===")
    header = f"{'Planner':<14} {'Grid':>4} {'Robots':>6}  {'Collisions':>12}  {'AvgCompTime':>12}  {'Throughput':>12}  {'LatencyMs':>10}"
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s['planner']:<14} {s['grid_size']:>4} {s['n_robots']:>6}  "
            f"{s['total_collisions_mean']:>10.1f}±{s['total_collisions_std']:<4.1f}  "
            f"{s['avg_completion_time_mean']:>10.1f}±{s['avg_completion_time_std']:<4.1f}  "
            f"{s['throughput_per_100_mean']:>10.4f}±{s['throughput_per_100_std']:<6.4f}  "
            f"{s['avg_planner_latency_ms_mean']:>8.3f}±{s['avg_planner_latency_ms_std']:<6.3f}"
        )
