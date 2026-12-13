#!/usr/bin/env python3
"""Compare all sketches on one stream under fixed memory budgets.

The paper's view: ONE algorithm, LogExpSketch, run in different
configurations, against the baselines it improves on (QSketch, ExpSketch
with float registers, WeightedHyperLogLog).

For every memory budget B (bytes) and every configuration:
  1. find the largest sketch size m whose STORED footprint fits in B
     (registers and seeds; see budget_accounting.py),
  2. build the sketch `--trials` times with different seeds on the same stream,
  3. report RSE, update throughput and estimation latency.

With --check the script asserts that each gated configuration's RSE stays
within a sanity factor of its theoretical value and exits non-zero otherwise,
so it doubles as a regression test for refactors.

Usage:
  python benchmark/compare_memory_budget.py
  python benchmark/compare_memory_budget.py --budgets 512 1024 2048 4096 \
      --n 10000 --trials 200 --check
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Callable

from weighted_cardinality_estimation import (
    FastExpSketch,
    FastExpSketchCustomFloat,
    FastExpSketchFloat32,
    LogExpSketch,
    MemoryFlag,
    QSketch,
    WeightedHyperLogLog,
    k_guideline,
    stat,
    v_max_guideline,
)


@dataclass
class Family:
    """One configuration: how to build it and what error to expect."""

    name: str
    make: Callable[[int, int], object]  # (m, seed) -> sketch
    weighted: bool = True
    # multiplier over 1/sqrt(m-2); quantized registers pay sqrt(rho) <= 1.04
    theory_factor: float = 1.0
    estimate: str = "estimate"  # method name used for the reported estimate
    checked: bool = True  # participates in --check gating


FAMILIES: list[Family] = [
    # ── baselines ────────────────────────────────────────────────────────────
    Family(
        "FastExpSketch[f64]",
        lambda m, s: FastExpSketch(m, seed=s),
    ),
    Family(
        "FastExpSketch[f32]",
        lambda m, s: FastExpSketchFloat32(m, seed=s),
    ),
    Family(
        "FastExpSketch[custom p=7,q=8]",
        lambda m, s: FastExpSketchCustomFloat(m, seed=s, exp_bits=8, mant_bits=7),
    ),
    Family(
        "QSketch[b=8] (Newton)",
        lambda m, s: QSketch(m, seed=s, amount_bits=8),
        theory_factor=1.04,
    ),
    Family(
        "WeightedHyperLogLog",
        lambda m, s: WeightedHyperLogLog(m, seed=s),
        theory_factor=1.30,
        # HLL family lacks small-range bias correction here; baseline only.
        checked=False,
    ),
    # ── LogExpSketch configurations ─────────────────────────────────────────
    Family(
        "LES(k=2) b=8 direct",  # QSketch registers + closed form
        lambda m, s: LogExpSketch(m, s, k=2.0, b=8),
        theory_factor=1.04,
        estimate="estimate_direct",
    ),
    Family(
        "LES(k=1.3) b=8 direct",  # tuning the grid ratio
        lambda m, s: LogExpSketch(m, s, k=1.3, b=8),
        theory_factor=1.006,
        estimate="estimate_direct",
    ),
    Family(
        "LES(k=guide, shift) b=6",
        lambda m, s: LogExpSketch(
            m, s, k=k_guideline(m, 6), b=6, shift=True
        ),
        theory_factor=1.02,
        estimate="estimate_direct",
    ),
    Family(
        "LES(b=6, v_max) shift",
        lambda m, s: LogExpSketch(m, s, b=6, v_max=v_max_guideline(m)),
        theory_factor=1.02,
    ),
    Family(
        "LES(b=10, v_max) shift",  # smallest algebra-capable config
        lambda m, s: LogExpSketch(m, s, b=10, v_max=v_max_guideline(m)),
        theory_factor=1.005,
    ),
]


from budget_accounting import stored_bytes  # noqa: E402


def total_memory(family: Family, m: int) -> int:
    return stored_bytes(family.make(m, 0))


def max_m_for_budget(family: Family, budget: int) -> int:
    """Largest m whose stored memory fits the budget (monotone in m)."""
    lo, hi = 1, max(2, budget * 2)  # >= 4 bits/register keeps true m below hi
    if total_memory(family, lo) > budget:
        return 0
    while total_memory(family, hi) <= budget:
        hi *= 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if total_memory(family, mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def run_family(
    family: Family,
    m: int,
    elements: list[str],
    weights: list[float],
    lam: float,
    trials: int,
) -> dict:
    errors = []
    est_times = []
    for seed in range(trials):
        sk = family.make(m, seed)
        if family.weighted:
            sk.add_many(elements, weights)
        else:
            sk.add_many(elements)
        t0 = time.perf_counter()
        est = getattr(sk, family.estimate)()
        est_times.append(time.perf_counter() - t0)
        errors.append(est / lam - 1.0)

    # update throughput: median of 3 timed passes on a fresh sketch
    upd = []
    for rep in range(3):
        sk = family.make(m, 10_000 + rep)
        t0 = time.perf_counter()
        if family.weighted:
            sk.add_many(elements, weights)
        else:
            sk.add_many(elements)
        upd.append(time.perf_counter() - t0)

    return {
        "rse": stat.compute_rse(errors),
        "bias": statistics.fmean(errors),
        "upd_ns": statistics.median(upd) / len(elements) * 1e9,
        "est_us": statistics.median(est_times) * 1e6,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budgets", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--n", type=int, default=10_000, help="distinct stream elements")
    ap.add_argument("--total-weight", type=float, default=None,
                    help="stream weight Lambda (default 5.5*n)")
    ap.add_argument("--dist", default="uniform", help="weight distribution")
    ap.add_argument("--stream-seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--check", action="store_true",
                    help="fail if any gated RSE exceeds sanity * theory")
    ap.add_argument("--sanity", type=float, default=1.5,
                    help="allowed RSE / theory ratio with --check")
    args = ap.parse_args()

    lam = args.total_weight if args.total_weight is not None else 5.5 * args.n
    elements, weights = stat.weighted_stream(
        n=args.n, total_weight=lam, dist=args.dist, seed=args.stream_seed
    )
    print(f"stream: n={args.n} distinct, Lambda={lam:g}, dist={args.dist}, "
          f"trials={args.trials}")

    failures: list[str] = []
    for budget in args.budgets:
        print(f"\n=== memory budget: {budget} bytes (stored footprint) ===")
        header = (f"{'configuration':<32} {'m':>6} {'bytes':>6} {'RSE%':>7} "
                  f"{'theo%':>7} {'bias%':>7} {'upd ns/el':>10} {'est us':>8}")
        print(header)
        print("-" * len(header))
        for fam in FAMILIES:
            m = max_m_for_budget(fam, budget)
            if m < 8:
                print(f"{fam.name:<32} {'--- does not fit ---':>20}")
                continue
            mem = total_memory(fam, m)
            res = run_family(fam, m, elements, weights, lam, args.trials)
            theory = fam.theory_factor / math.sqrt(m - 2)
            flag = "" if fam.checked else "  (not gated)"
            if (args.check and fam.checked
                    and res["rse"] > args.sanity * theory):
                flag = "  <-- FAIL"
                failures.append(f"{fam.name} @ {budget}B: RSE {res['rse']:.4f} "
                                f"> {args.sanity} * {theory:.4f}")
            print(f"{fam.name:<32} {m:>6} {mem:>6} {100*res['rse']:>7.2f} "
                  f"{100*theory:>7.2f} {100*res['bias']:>7.2f} "
                  f"{res['upd_ns']:>10.0f} {res['est_us']:>8.1f}{flag}")

    if args.check:
        if failures:
            print("\nCHECK FAILED:")
            for f in failures:
                print("  " + f)
            return 1
        print("\nCHECK PASSED: all gated configurations within "
              f"{args.sanity}x of theoretical RSE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
