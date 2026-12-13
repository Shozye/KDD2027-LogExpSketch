#!/usr/bin/env python3
"""Estimation latency: the direct closed form against QSketch's iteration.

Times a single cardinality query on a built sketch:
  FES [f64]  closed-form estimator,
  QS b=8     the QSketch iterative estimator,
  LES        the direct estimator of the paper.

Sweep over m at fixed scale, plus a scale sweep for QS at fixed m,
because its iteration count and stopping rule may depend on the scale.
Each reported number is the median of five groups of back-to-back
calls; every group runs long enough to dominate timer resolution, and
a warmup precedes the timing. Sketch building is untimed.

Raw per-group times go to results/estimate-latency.json.

Usage:
  python benchmark/estimate_latency.py [--n 20000] [--reps 5]
"""

from __future__ import annotations

import argparse
import statistics

from weighted_cardinality_estimation import (
    FastExpSketch,
    LogExpSketch,
    QSketch,
    stat,
    v_max_guideline,
)

from results_io import save_result
from budget_table import measure_estimate_latency

MS = (256, 1024, 4096)
QS_SCALES = (1e2, 1e4, 1e6, 1e8, 1e10, 1e12)


def time_estimate(sk, reps: int, target: float = 0.25):
    _median, groups, _calls = measure_estimate_latency(
        sk, "estimate", reps=reps, target=target
    )
    return groups


def build(make, n: int, total: float):
    els, ws = stat.weighted_stream(n=n, total_weight=total,
                                   dist="uniform", seed=0)
    sk = make()
    sk.add_many(els, ws)
    return sk


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    raw = {"sweep_m": {}, "qs_scale": {}, "qs_diagnostics": {}}
    print(f"n={args.n} elements, total weight 1e5; medians of {args.reps} groups")
    print(f"{'method':28s} " + " ".join(f"m={m:>5d}" for m in MS) + "   [us/query]")
    for name, mk in [
        ("FES [f64]", lambda m: FastExpSketch(m, seed=0)),
        ("QS $b{=}8$", lambda m: QSketch(m, seed=0, amount_bits=8)),
        ("LES$(b{=}10,v_{\\max})$",
         lambda m: LogExpSketch(m, 0, b=10, v_max=v_max_guideline(m))),
    ]:
        cells = []
        raw["sweep_m"][name] = {}
        for m in MS:
            sk = build(lambda: mk(m), args.n, 1e5)
            groups = time_estimate(sk, args.reps)
            raw["sweep_m"][name][f"m={m}"] = groups
            cells.append(statistics.median(groups))
        print(f"{name:28s} " + " ".join(f"{c:7.1f}" for c in cells))

    print("\nQS latency vs scale (m=1024):")
    for lam in QS_SCALES:
        sk = build(lambda: QSketch(1024, seed=0, amount_bits=8), args.n, lam)
        estimate, iterations, converged = sk.estimate_with_diagnostics()
        groups = time_estimate(sk, args.reps)
        raw["qs_scale"][f"lambda={lam:g}"] = groups
        raw["qs_diagnostics"][f"lambda={lam:g}"] = {
            "estimate": estimate,
            "iterations": iterations,
            "converged": converged,
        }
        status = "converged" if converged else "GUARD"
        print(
            f"  Lambda={lam:8.0e}: {statistics.median(groups):9.1f} us/query"
            f"  iterations={iterations:5d}  {status}"
        )

    path = save_result(
        "estimate-latency",
        {"n": args.n, "reps": args.reps, "ms": list(MS),
         "qs_scales": [f"{s:g}" for s in QS_SCALES]},
        raw,
    )
    print(f"raw results -> {path}")


if __name__ == "__main__":
    main()
