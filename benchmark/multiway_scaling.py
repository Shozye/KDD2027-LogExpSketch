#!/usr/bin/env python3
"""How multiway queries behave as the number of sets p grows.

Theorem "multiway" is stated for FIXED p: the o(1) term hides whatever
the reconstruction does as the lattice grows. This script measures that
dependence directly.

Two query families, both verified irreducible to a two-set operation for
every p >= 3 (query_reducibility.py), sit at opposite ends of the subset
lattice:

  every  = S_1 n ... n S_p          region {1..p}, the DEEPEST node
  unique = elements in exactly one set     regions {i}, the SHALLOWEST

The depth is what the recursion in the paper's multiway correction pays
for. A singleton region has no proper nonempty subset, so rho~_{i} is a
single corrected two-set difference; the full intersection sits at the
top, so rho~_{[p]} = 1 - (sum over all 2^p - 2 other regions), and every
one of those carries its own O(ln k) rounding noise. If the p-dependence
of the o(1) term matters anywhere, it shows up as the gap between these
two curves.

Both families are measured at the SAME rho_F, so the prediction
1/sqrt(rho_F m) is identical and the only difference is lattice depth.
Elements join each set independently with probability q, and q is solved
per (family, p) so that the target share is hit exactly; the reported
prediction uses the realized share of each trial.

Usage:
  python benchmark/multiway_scaling.py [--p-max 8] [--trials 300]
  python benchmark/multiway_scaling.py --cost-only [--cost-p-max 18]
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time

import numpy as np

from weighted_cardinality_estimation import LogExpSketch

from multiway import estimate_expression, region_shares
from query_reducibility import is_binary_reducible
from les_grid import guideline_v_max
from results_io import load_result, save_result

WEIGHT_RANGE = (1.0, 10.0)


def masks_of(family: str, p: int) -> set[int]:
    if family == "every":
        return {(1 << p) - 1}
    if family == "unique":
        return {1 << i for i in range(p)}
    raise ValueError(family)


def nominal_share(family: str, p: int, q: float) -> float:
    """Share of the query among elements that lie in at least one set."""
    nonempty = 1.0 - (1.0 - q) ** p
    if nonempty <= 0.0:
        return 0.0
    if family == "every":
        return q**p / nonempty
    return p * q * (1.0 - q) ** (p - 1) / nonempty


def solve_q(family: str, p: int, target: float) -> float:
    """Membership probability that puts the query at the target share.

    Monotone in q (increasing for `every`, decreasing for `unique`), so
    plain bisection is enough.
    """
    lo, hi = 1e-9, 1.0 - 1e-9
    increasing = nominal_share(family, p, hi) > nominal_share(family, p, lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (nominal_share(family, p, mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build(p: int, m: int, b: int, q: float, n: int, seed: int):
    """p sketches over one universe, plus the exact share of each family.

    All p sketches share the sketch seed, as the merge and the argmax
    comparison require. Memberships are redrawn until nonempty so that the
    universe is exactly the union.
    """
    rng = np.random.default_rng(seed)
    bits = rng.random((n, p)) < q
    empty = ~bits.any(axis=1)
    while empty.any():
        bits[empty] = rng.random((int(empty.sum()), p)) < q
        empty = ~bits.any(axis=1)
    w = rng.uniform(*WEIGHT_RANGE, n)
    ids = np.array([f"e{j}" for j in range(n)], dtype=object)

    vmax = guideline_v_max(m)
    sketches = [LogExpSketch(m, seed, b=b, v_max=vmax) for _ in range(p)]
    for i in range(p):
        sel = bits[:, i]
        sketches[i].add_many(ids[sel].tolist(), w[sel])

    total = float(w.sum())
    degree = bits.sum(axis=1)
    truth = {
        "every": float(w[degree == p].sum()),
        "unique": float(w[degree == 1].sum()),
    }
    return sketches, truth, total


def run_family(family: str, p: int, m: int, b: int, n: int, target: float,
               trials: int) -> dict:
    q = solve_q(family, p, target)
    masks = masks_of(family, p)
    errs, shares, secs = [], [], []
    for seed in range(trials):
        sketches, truth, total = build(p, m, b, q, n, seed)
        if truth[family] <= 0.0:
            continue
        t0 = time.perf_counter()
        est = estimate_expression(sketches, lambda A: A in masks)
        secs.append(time.perf_counter() - t0)
        errs.append(est / truth[family] - 1.0)
        shares.append(truth[family] / total)
    e = np.asarray(errs)
    rho = float(np.mean(shares))
    rse = math.sqrt(float(np.mean(e**2)))
    pred = 1.0 / math.sqrt(rho * m)
    return {
        "family": family, "p": p, "q": q, "rho_F": rho,
        "rse": rse, "pred": pred, "ratio": rse / pred,
        "bias": float(e.mean()),
        "sem": float(e.std(ddof=1) / math.sqrt(len(e))),
        "query_ms": 1e3 * statistics.median(secs),
        "errors": e,
    }


def cost_vs_p(p_max: int, m: int, b: int, n: int, reps: int) -> list[dict]:
    """Query cost as p grows: the O(m p) scan against the O(p 2^p) lattice.

    Accuracy needs controlled region shares and so stops early; the cost
    does not care what the sketches contain, so this sweep runs further to
    locate the p where the exponential term takes over.
    """
    out = []
    vmax = guideline_v_max(m)
    for p in range(2, p_max + 1):
        rng = np.random.default_rng(p)
        ids = np.array([f"e{j}" for j in range(n)], dtype=object)
        w = rng.uniform(*WEIGHT_RANGE, n)
        sketches = [LogExpSketch(m, 7, b=b, v_max=vmax) for _ in range(p)]
        bits = rng.random((n, p)) < 0.5
        for i in range(p):
            sel = bits[:, i]
            if sel.any():
                sketches[i].add_many(ids[sel].tolist(), w[sel])
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            region_shares(sketches)
            ts.append(time.perf_counter() - t0)
        out.append({"p": p, "regions": (1 << p) - 1,
                    "query_ms": 1e3 * statistics.median(ts)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p-max", type=int, default=8)
    ap.add_argument("--p-min", type=int, default=2)
    ap.add_argument("--tag", default="",
                    help="suffix for the results file, so side runs (a b "
                         "sweep, say) do not overwrite the main one")
    ap.add_argument("--m", type=int, default=1024)
    ap.add_argument("--b", type=int, default=8)
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--rho", type=float, nargs="+", default=[0.10, 0.02],
                    help="target shares; the finite-k penalty is known to "
                         "bite at small rho_F, so p is swept at each level")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--cost-p-max", type=int, default=16)
    ap.add_argument("--cost-reps", type=int, default=9)
    ap.add_argument("--cost-only", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if a query drifts from its "
                         "prediction by more than the gate below")
    args = ap.parse_args()

    # Tripwire, not a fit. The deep query carries the finite-k penalty
    # (2.27x at b=6 and rho_F=0.02, 1.30x at b=8), the shallow one does
    # not, and neither grows with p. The gates sit above the measured
    # spread with room for the noise of a short run.
    GATES = {"every": 1.6, "unique": 1.3}

    rows, ok = [], True
    if args.cost_only:
        # timings are only meaningful on an otherwise idle machine, so the
        # cost sweep is re-runnable on its own; keep the accuracy rows
        try:
            rows = load_result("multiway-scaling" + args.tag)["data"]["accuracy"]
        except (FileNotFoundError, KeyError):
            pass
    else:
        for target in args.rho:
            for p in range(args.p_min, args.p_max + 1):
                for family in ("every", "unique"):
                    reducible = is_binary_reducible(masks_of(family, p), p)
                    if p >= 3 and reducible:
                        raise SystemExit(
                            f"{family} at p={p} is binary-reducible, so it "
                            f"does not test the multiway theorem")
                    row = run_family(family, p, args.m, args.b, args.n,
                                     target, args.trials)
                    row["rho_target"] = target
                    row["reducible"] = reducible
                    rows.append(row)

        print(f"m={args.m}, b={args.b}, n={args.n}, {args.trials} seeds")
        print("query   p  regions      q  rho_F     RSE   pred  ratio    "
              "bias   ms")
        for target in args.rho:
            print(f"--- target rho_F = {target:g} " + "-" * 44)
            for r in (r for r in rows if r["rho_target"] == target):
                tag = "  (2-set)" if r["reducible"] else ""
                if args.check and r["ratio"] > GATES[r["family"]]:
                    ok, tag = False, "  <-- FAIL"
                print(f"{r['family']:6s} {r['p']:2d} {(1<<r['p'])-1:8d} "
                      f"{r['q']:6.3f} {r['rho_F']:6.3f} "
                      f"{100*r['rse']:6.2f}%{100*r['pred']:6.2f}% "
                      f"{r['ratio']:5.2f}x {100*r['bias']:+6.2f}% "
                      f"{r['query_ms']:5.2f}{tag}")

        print("\nratio RSE / prediction, by lattice depth:")
        for target in args.rho:
            for family in ("every", "unique"):
                vals = [f"p={r['p']}:{r['ratio']:.2f}" for r in rows
                        if r["family"] == family and r["rho_target"] == target]
                print(f"  rho={target:<5g} {family:6s} " + "  ".join(vals))

    cost = cost_vs_p(args.cost_p_max, args.m, args.b, 20_000, args.cost_reps)
    print(f"\nquery cost vs p (m={args.m}, median of {args.cost_reps}):")
    for c in cost:
        print(f"  p={c['p']:2d}  regions={c['regions']:7d}  "
              f"{c['query_ms']:8.3f} ms")

    path = save_result(
        "multiway-scaling" + args.tag,
        {"m": args.m, "b": args.b, "n": args.n, "rho_target": args.rho,
         "trials": args.trials, "p_min": args.p_min, "p_max": args.p_max},
        {"accuracy": rows, "cost": cost},
    )
    print(f"\nraw results -> {path}")
    if args.check:
        print("CHECK PASSED" if ok else "CHECK FAILED")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
