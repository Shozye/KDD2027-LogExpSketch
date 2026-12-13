#!/usr/bin/env python3
"""Steady-state query latency for the fixed-memory configurations of Table 2.

This benchmark is intentionally separate from ``budget_table.py``.  Accuracy
needs many independently built sketches, whereas latency needs many repeated
queries per timer interval.  Timing one Python call per accuracy trial makes
the timer and binding overhead a substantial part of the fastest estimators.

For each method, this script builds one deterministic sketch, performs a
warmup, and measures groups of back-to-back calls.  Every group targets at
least ``--target-seconds`` of wall time.  The median and every raw group are
saved to ``results/budget-latency.json``.

Usage:
  python benchmark/budget_latency.py --budget 4096 --lambda 1e6
"""

from __future__ import annotations

import argparse

from weighted_cardinality_estimation import QSketch, stat

from budget_accounting import max_m_for_budget, stored_bytes
from budget_table import measure_estimate_latency, methods
from results_io import save_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--n", type=int, default=20_000)
    parser.add_argument("--lambda", dest="lam", type=float, default=1e6)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--target-seconds", type=float, default=0.25)
    parser.add_argument(
        "--tag",
        default="",
        help="suffix for the result filename, e.g. --tag=-lambda1e12",
    )
    args = parser.parse_args()

    elements, weights = stat.weighted_stream(
        n=args.n, total_weight=args.lam, dist="uniform", seed=0
    )

    print(
        f"budget={args.budget} B, n={args.n}, Lambda={args.lam:g}; "
        f"median of {args.reps} groups"
    )
    print(f"{'method':10s} {'b':>3} {'m':>6} {'est us':>10} {'calls/group':>12}")

    raw = {}
    for label, bits, _grid_ratio, estimate_attr, make in methods():
        m = max_m_for_budget(make, args.budget)
        sketch = make(m, 0)
        sketch.add_many(elements, weights)

        diagnostics = None
        if isinstance(sketch, QSketch):
            estimate, iterations, converged = sketch.estimate_with_diagnostics()
            diagnostics = {
                "estimate": estimate,
                "iterations": iterations,
                "converged": converged,
            }

        median, groups, calls = measure_estimate_latency(
            sketch,
            estimate_attr,
            reps=args.reps,
            target=args.target_seconds,
        )
        print(f"{label:10s} {bits:>3} {m:>6} {median:>10.3f} {calls:>12}")
        raw[f"{label} b={bits}"] = {
            "m": m,
            "stored_bytes": stored_bytes(sketch),
            "estimate_attr": estimate_attr,
            "calls_per_group": calls,
            "groups_us": groups,
            "median_us": median,
            "diagnostics": diagnostics,
        }

    q_time = raw["QS b=8"]["median_us"]
    print("\nQSketch / LogExpSketch:")
    q_diagnostics = raw["QS b=8"]["diagnostics"]
    if q_diagnostics is not None and not q_diagnostics["converged"]:
        print("  not reported: QSketch reached the iteration limit")
    else:
        for bits in (6, 8, 10):
            ratio = q_time / raw[f"LES b={bits}"]["median_us"]
            print(f"  b={bits}: {ratio:.2f}x")

    path = save_result(
        f"budget-latency{args.tag}",
        {
            "budget": args.budget,
            "n": args.n,
            "lambda": args.lam,
            "reps": args.reps,
            "target_seconds": args.target_seconds,
        },
        raw,
    )
    print(f"raw results -> {path}")


if __name__ == "__main__":
    main()
