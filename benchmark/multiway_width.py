#!/usr/bin/env python3
"""Register width sweep for the MULTIWAY set expression.

The appendix width sweep covers union, intersection, difference and the
corrected Jaccard, i.e. everything that two-set queries need. The
multiway reconstruction of Section 5.2 is the one operation it does not
cover, and it is also the most demanding one: recovering a region share
subtracts cumulative shares of neighbouring regions, so each of them
contributes its own O(ln k) rounding noise.

This script fills that gap. It runs the turnover expression
F = ((S1 n S2) \\ S3) u (S3 \\ (S1 u S2)) at several register widths and
compares against float32 running the continuous ExpSketch scheme on the same
groups, so the table can state at which b the whole algebra of Section 5
matches floating point.

Raw per-trial errors go to results/multiway-width.json.

Usage:
  python benchmark/multiway_width.py [--m 1024] [--trials 300]
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from weighted_cardinality_estimation import (
    FastExpSketch,
    FastExpSketchFloat32,
    LogExpSketch,
)

from multiway import estimate_expression
from multiway_expression import F_MASKS, EXPR, SCENARIOS, N_PER_GROUP
from query_reducibility import assert_truly_multiway
from les_grid import guideline_v_max
from results_io import save_result

WIDTHS = (6, 8, 10, 12)


def build(make, group_w, seed):
    """Three sketches over the seven Venn groups, shared element weights."""
    rng = np.random.default_rng(seed)
    sketches = [make(seed) for _ in range(3)]
    for mask, total_w in group_w.items():
        raw = rng.uniform(1, 10, N_PER_GROUP)
        weights = raw * (total_w / raw.sum())
        for idx, w in enumerate(weights):
            for i in range(3):
                if mask >> i & 1:
                    sketches[i].add(f"g{mask}e{idx}", w)
    return sketches


def f32_expression(sketches, m):
    """The continuous ExpSketch scheme: argmin-set frequencies times the union."""
    R = np.stack([np.asarray(s.get_registers()) for s in sketches])
    vmin = R.min(axis=0)
    masks = np.zeros(m, dtype=np.int64)
    for i in range(R.shape[0]):
        masks |= (R[i] == vmin).astype(np.int64) << i
    share = float(np.isin(masks, list(F_MASKS)).mean())
    return share * (m - 1) / float(vmin.sum())


def measure(make, group_w, m, trials, estimator):
    truth = sum(group_w[a] for a in F_MASKS)
    errs = []
    for seed in range(trials):
        sk = build(make, group_w, seed)
        errs.append(estimator(sk) / truth - 1.0)
    e = np.asarray(errs)
    return e, math.sqrt(float(np.mean(e**2)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=int, default=1024)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--scenario", default="rho_F=0.25",
                    help="share profile from multiway_expression.SCENARIOS")
    args = ap.parse_args()

    assert_truly_multiway(F_MASKS, p=3, expr=EXPR)
    _, group_w = SCENARIOS[args.scenario]
    rho_f = sum(group_w[a] for a in F_MASKS) / sum(group_w.values())
    pred = 1.0 / math.sqrt(rho_f * args.m)
    vmax = guideline_v_max(args.m)

    print(f"F = {EXPR}, {args.scenario} (rho_F={rho_f:.2f}), "
          f"m={args.m}, {args.trials} trials")
    print(f"prediction 1/sqrt(rho_F m) = {100*pred:.2f}%\n")

    raw = {"rho_F": rho_f, "prediction": pred, "m": args.m,
           "trials": args.trials, "scenario": args.scenario, "by_width": {}}
    for b in WIDTHS:
        e, rse = measure(lambda s: LogExpSketch(args.m, s, b=b, v_max=vmax),
                         group_w, args.m, args.trials,
                         lambda sk: estimate_expression(
                             sk, lambda A: A in F_MASKS))
        raw["by_width"][f"b={b}"] = {"rse": rse, "bias": float(e.mean()),
                                     "errors": e.tolist()}
        print(f"  LES b={b:<3} RSE={100*rse:5.2f}%  "
              f"({rse/pred:.2f}x prediction)")

    e, rse = measure(lambda s: FastExpSketchFloat32(args.m, seed=s),
                     group_w, args.m, args.trials,
                     lambda sk: f32_expression(sk, args.m))
    raw["f32"] = {"rse": rse, "bias": float(e.mean()), "errors": e.tolist()}
    print(f"  FES [f32]  RSE={100*rse:5.2f}%  ({rse/pred:.2f}x prediction)")

    # float64 as well: at equal m the two float widths should agree, so the
    # comparison does not depend on which of them is taken as the reference.
    e, rse = measure(lambda s: FastExpSketch(args.m, seed=s),
                     group_w, args.m, args.trials,
                     lambda sk: f32_expression(sk, args.m))
    raw["f64"] = {"rse": rse, "bias": float(e.mean()), "errors": e.tolist()}
    print(f"  FES [f64]  RSE={100*rse:5.2f}%  ({rse/pred:.2f}x prediction)")

    print("\nLaTeX column (multiway RSE [%], one row per width):")
    for b in WIDTHS:
        print(f"  b={b}: {100*raw['by_width'][f'b={b}']['rse']:.1f}")
    print(f"  f32 : {100*raw['f32']['rse']:.1f}")
    print(f"  pred: {100*pred:.1f}")

    path = save_result("multiway-width",
                       {"m": args.m, "trials": args.trials,
                        "widths": list(WIDTHS), "expression": EXPR,
                        "scenario": args.scenario}, raw)
    print(f"\nraw results -> {path}")


if __name__ == "__main__":
    main()
