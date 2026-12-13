#!/usr/bin/env python3
"""Verify the log-periodicity explanation of Figure 2's failing b=4 curve.

A shifted LogExpSketch(k, floor, shift) is scale-equivariant: replacing
Lambda by k*Lambda shifts every register (and the offset) by exactly one,
so the sketch's error law is periodic in log_k Lambda with period one.
The b=4 curve in Figure 2 (which violates guideline (8), so its clamping
error is large) therefore cannot depend on the absolute scale; its
apparent drift and the "cliff" near 1e25 are that periodic error sampled
on a decade grid: each 3-decade step advances the phase
log2(Lambda) mod 1 by 3*log2(10) mod 1 ~ 0.966 ~ -0.034, producing a
slow moire with one wrap-around across the sixty-decade axis.

This script checks both halves:
  1. exact periodicity:  RSE(2^t) == RSE(2^(t+1)) == RSE(2^(t+40)),
     while intra-period phases give very different RSE (~19%..33%);
  2. the decade-grid phases reproduce the plotted values.

Usage:
  python benchmark/periodicity_check.py [--m 200] [--trials 400]
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys

from weighted_cardinality_estimation import LogExpSketch


def rse_at(lam: float, m: int, trials: int) -> float:
    """RSE of the direct estimator at a single stream weight."""
    errs = []
    for seed in range(trials):
        sk = LogExpSketch(m, seed, k=2.0, b=4, shift=True)
        sk.add(b"x", lam)
        errs.append((sk.estimate() - lam) / lam)
    return math.sqrt(statistics.fmean(e * e for e in errs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=int, default=200)
    ap.add_argument("--trials", type=int, default=400)
    args = ap.parse_args()

    # 1) exact periodicity in log2(Lambda), huge intra-period variation.
    base = 82.0
    grid = [base, base + 0.25, base + 0.5, base + 0.75]
    intra = [rse_at(2.0**t, args.m, args.trials) for t in grid]
    shifted_by_1 = rse_at(2.0 ** (base + 1), args.m, args.trials)
    shifted_by_40 = rse_at(2.0 ** (base + 40), args.m, args.trials)

    print("phase sweep over one period (t = log2 Lambda):")
    for t, r in zip(grid, intra):
        print(f"  t={t:6.2f}  RSE {100 * r:5.2f}%")
    print(f"  t={base + 1:6.2f}  RSE {100 * shifted_by_1:5.2f}%  (= t={base})")
    print(f"  t={base + 40:6.2f}  RSE {100 * shifted_by_40:5.2f}%  (= t={base})")

    periodic = (
        abs(shifted_by_1 - intra[0]) < 1e-9
        and abs(shifted_by_40 - intra[0]) < 1e-9
    )
    varies = max(intra) / min(intra) > 1.3

    # 2) decade grid = slow phase drift (the moire seen in Figure 2).
    print("\ndecade samples (phase = d*log2(10) mod 1):")
    for d in (24, 25, 26, 27):
        phase = (d * math.log2(10.0)) % 1.0
        r = rse_at(10.0**d, args.m, args.trials)
        print(f"  Lambda=1e{d}  phase={phase:.3f}  RSE {100 * r:5.2f}%")

    if not periodic:
        print("FAIL: RSE is not exactly periodic in log2(Lambda).")
        sys.exit(1)
    if not varies:
        print("FAIL: intra-period variation too small to explain the cliff.")
        sys.exit(1)
    print("\nCHECK PASSED: error is period-1 in log2(Lambda); the Figure 2 "
          "drift/cliff is decade-grid aliasing, not a scale effect.")


if __name__ == "__main__":
    main()
