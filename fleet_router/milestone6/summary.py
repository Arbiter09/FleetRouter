"""
Milestone 6 – Summary Statistics Printer
==========================================
Reads benchmark_results.csv and prints a formatted markdown table suitable
for pasting directly into the README.  Also saves results/summary.csv.

This exists as a separate module from runner.py so it can be re-run without
re-running the full benchmark (which takes ~30 seconds).
"""

from __future__ import annotations

import csv
import os
import statistics
from collections import defaultdict


METRIC_DISPLAY = {
    "total_collisions":        ("Collisions",         ".1f"),
    "avg_completion_time":     ("AvgCompTime (steps)", ".1f"),
    "throughput_per_100":      ("Throughput",          ".4f"),
    "avg_planner_latency_ms":  ("Latency (ms)",        ".4f"),
    "tasks_completed":         ("TasksDone",           ".1f"),
}


def compute_and_save_summary(
    csv_path: str = "results/benchmark_results.csv",
    out_path: str = "results/summary.csv",
) -> list[dict]:
    rows: list[dict] = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (row["planner"], int(row["grid_size"]), int(row["n_robots"]))
        groups[key].append(row)

    summaries = []
    for (planner, gs, nr), grp in sorted(groups.items()):
        s: dict = {
            "planner": planner,
            "grid_size": gs,
            "n_robots": nr,
            "n_trials": len(grp),
        }
        for col in METRIC_DISPLAY:
            vals = [float(r[col]) for r in grp]
            s[f"{col}_mean"] = round(statistics.mean(vals), 4)
            s[f"{col}_std"] = round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 4)
        summaries.append(s)

    # Save summary CSV.
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if summaries:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)
        print(f"Summary saved to {out_path}")

    return summaries


def print_markdown_table(summaries: list[dict]) -> None:
    """Print a GitHub-flavoured markdown table of summary statistics."""
    print("\n| Planner | Grid | Robots | Collisions (mean±std) | "
          "AvgCompTime | Throughput | Latency (ms) |")
    print("|:--------|:----:|:------:|:---------------------:|"
          ":-----------:|:----------:|:------------:|")
    for s in summaries:
        print(
            f"| {s['planner']:<12} | {s['grid_size']:>4} | {s['n_robots']:>6} | "
            f"{s['total_collisions_mean']:>8.1f} ± {s['total_collisions_std']:<6.1f} | "
            f"{s['avg_completion_time_mean']:>8.1f} ± {s['avg_completion_time_std']:<5.1f} | "
            f"{s['throughput_per_100_mean']:>6.4f} ± {s['throughput_per_100_std']:<6.4f} | "
            f"{s['avg_planner_latency_ms_mean']:>6.4f} ± {s['avg_planner_latency_ms_std']:<6.4f} |"
        )


if __name__ == "__main__":
    summaries = compute_and_save_summary()
    print_markdown_table(summaries)
