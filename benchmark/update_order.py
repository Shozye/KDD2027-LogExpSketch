#!/usr/bin/env python3
"""Does the arrival order of the weights change the update cost?

The final sketch does not depend on stream order, but the update cost
does: the early-stopping test compares the incoming value against the
current registers, so an element heavier than everything seen so far
touches many registers, while a light one stops almost immediately.

Three orders of the same stream, all normalised to the same Lambda so
the sketches sit at the same operating point and only the order varies:

  uniform   random weights, what the budget table reports
  const     every weight equal
  linear    strictly increasing, the worst case for early stopping

Usage:
  python benchmark/update_order.py [--budget 4096] [--n 1000000]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from budget_table import max_m_for_budget, methods

from weighted_cardinality_estimation import stat

from results_io import save_result


def orders_of(n: int, lam: float, seed: int):
    """The three weight vectors, sharing one element list."""
    elems, w_uniform = stat.weighted_stream(n=n, total_weight=lam,
                                            dist="uniform", seed=seed)
    growing = np.arange(1, n + 1, dtype=float)
    return elems, {
        "uniform": w_uniform,
        "const": [lam / n] * n,
        "linear": (growing / growing.sum() * lam).tolist(),
    }


def per_element_ns(make, m: int, elems, ws, reps: int) -> float:
    """Median over `reps` full passes, divided by the stream length.

    Sketch construction stays outside the timer, as in budget_table.py.
    """
    out = []
    for r in range(reps):
        sk = make(m, 10_000 + r)
        t0 = time.perf_counter()
        sk.add_many(elems, ws)
        out.append((time.perf_counter() - t0) / len(elems) * 1e9)
    return statistics.median(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--lambda", dest="lam", type=float, default=1.0e6)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    elems, orders = orders_of(args.n, args.lam, seed=0)
    names = list(orders)

    print(f"budget {args.budget} B, n={args.n}, Lambda={args.lam:g}, "
          f"median of {args.reps} passes")
    print(f"{'method':10s} {'b':>3} {'m':>6} "
          + " ".join(f"{o:>9}" for o in names) + "   lin/unif")

    rows = []
    for label, b, _tfac, _est_attr, make in methods():
        m = max_m_for_budget(make, args.budget)
        ns = {o: per_element_ns(make, m, elems, ws, args.reps)
              for o, ws in orders.items()}
        rows.append({"method": label, "b": b, "m": m, "ns": ns,
                     "ratio": ns["linear"] / ns["uniform"]})
        print(f"{label:10s} {b:>3} {m:>6} "
              + " ".join(f"{ns[o]:9.1f}" for o in names)
              + f"   {ns['linear'] / ns['uniform']:6.2f}x")

    worst = max(rows, key=lambda r: r["ratio"])
    print(f"\nworst slowdown under increasing weights: "
          f"{worst['ratio']:.2f}x ({worst['method']})")

    path = save_result(
        "update-order",
        {"budget": args.budget, "n": args.n, "lambda": args.lam,
         "reps": args.reps},
        {"rows": rows},
    )
    print(f"raw results -> {path}")


if __name__ == "__main__":
    main()
