#!/usr/bin/env python3
"""Controlled two-set scenarios for the main-text set-operation table.

Each scenario fixes the three disjoint region shares of the union weight:
  alpha = |A \\ B|_w / |A u B|_w,
  beta  = |B \\ A|_w / |A u B|_w,
  J     = |A n B|_w / |A u B|_w,      alpha + beta + J = 1.
Positive weights inside every region are rescaled to the prescribed
share, so the shares are exact by construction (only region totals
matter for the register law).

Scenarios:
  balanced          0.30 / 0.30 / 0.40   base case
  high similarity   0.05 / 0.05 / 0.90   small differences
  rare difference   0.002 / 0.198 / 0.80 strong RSE amplification
  asymmetric        0.05 / 0.45 / 0.50   both differences differ

For LES(b=8, v_max) and FES [f32] at the same m we report RBias and RSE
of union, intersection, both differences, and the corrected Jaccard,
next to the predictions (union: 1/sqrt(m-2); Lemma two-set-accuracy:
1/sqrt(rho m) for intersection and differences; Jaccard:
sqrt((1-J)/(m J))). Raw per-trial errors go to
results/set-operations-scenarios.json.

Usage:
  python benchmark/set_operation_scenarios.py [--m 1024] [--trials 500]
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

from set_operations import float_difference
from les_grid import guideline_v_max
from results_io import save_result

SCENARIOS = [
    ("balanced", 0.30, 0.30, 0.40),
    ("high similarity", 0.05, 0.05, 0.90),
    ("rare difference", 0.002, 0.198, 0.80),
    ("asymmetric", 0.05, 0.45, 0.50),
]
TOTAL_W = 1.0e6
N_PER_REGION = 300
QUANTITIES = ("union", "inter", "diffA", "diffB", "jacc")


def build_regions(alpha: float, beta: float, jacc: float, seed: int,
                  n_per_region: int = N_PER_REGION):
    """Three regions (A-only, B-only, common) with exact weight shares.

    The element count per region is a knob rather than a constant: the
    shares fix the sketch's accuracy, but a region built from few heavy
    elements carries extra spread of its own, so the check that the
    measurement is insensitive to it is worth being able to run.
    """
    assert abs(alpha + beta + jacc - 1.0) < 1e-12
    rng = np.random.default_rng(seed)

    def part(prefix: str, share: float):
        raw = rng.uniform(1.0, 10.0, size=n_per_region)
        weights = raw * (share * TOTAL_W / raw.sum())
        return [f"{prefix}{i}" for i in range(n_per_region)], weights.tolist()

    return part("a", alpha), part("b", beta), part("c", jacc)


def run_scenario(alpha, beta, jacc, m, b, vmax, trials, universe_seed,
                 n_per_region=N_PER_REGION):
    (ae, aw), (be, bw), (ce, cw) = build_regions(alpha, beta, jacc,
                                                 universe_seed,
                                                 n_per_region)
    true = {
        "union": TOTAL_W,
        "inter": jacc * TOTAL_W,
        "diffA": alpha * TOTAL_W,
        "diffB": beta * TOTAL_W,
        "jacc": jacc,
    }
    errs = {name: {k: [] for k in QUANTITIES}
            for name in ("les", "f32", "f64")}
    for s in range(trials):
        for name, make in (
            ("les", lambda: LogExpSketch(m, s, b=b, v_max=vmax)),
            ("f32", lambda: FastExpSketchFloat32(m, seed=s)),
            ("f64", lambda: FastExpSketch(m, seed=s)),
        ):
            skA = make(); skA.add_many(ce + ae, cw + aw)
            skB = make(); skB.add_many(ce + be, cw + bw)
            skU = make(); skU.add_many(ce + ae, cw + aw)
            skU.merge(skB)
            est_union = skU.estimate()
            if hasattr(skA, "jaccard_corrected"):
                j_hat = skA.jaccard_corrected(skB)
                est_da = skA.estimate_difference(skB)
                est_db = skB.estimate_difference(skA)
            else:
                j_hat = skA.jaccard_struct(skB)
                est_da = float_difference(skA, skB, est_union)
                est_db = float_difference(skB, skA, est_union)
            for k, est in [("union", est_union),
                           ("inter", j_hat * est_union),
                           ("diffA", est_da), ("diffB", est_db),
                           ("jacc", j_hat)]:
                errs[name][k].append(est / true[k] - 1.0)
    pred = {
        "union": 1.0 / math.sqrt(m - 2),
        "inter": 1.0 / math.sqrt(jacc * m),
        "diffA": 1.0 / math.sqrt(alpha * m),
        "diffB": 1.0 / math.sqrt(beta * m),
        "jacc": math.sqrt((1.0 - jacc) / (m * jacc)),
    }
    return errs, pred


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=int, default=1024)
    ap.add_argument("--b", type=int, default=8)
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--universe-seed", type=int, default=0)
    ap.add_argument("--n-per-region", type=int, default=N_PER_REGION)
    args = ap.parse_args()

    vmax = guideline_v_max(args.m)
    print(f"m={args.m}, b={args.b}, trials={args.trials}, v_max={vmax:g}")

    raw = {}
    latex = []
    worst_bias = (0.0, "")
    worst_gap = (0.0, "")
    for label, alpha, beta, jacc in SCENARIOS:
        errs, pred = run_scenario(alpha, beta, jacc, args.m, args.b, vmax,
                                  args.trials, args.universe_seed,
                                  args.n_per_region)
        raw[label] = {"alpha": alpha, "beta": beta, "jacc": jacc,
                      "predictions": pred, "errors": errs}
        print(f"\n{label}: alpha={alpha:g}, beta={beta:g}, J={jacc:g}")
        header = (f"  {'':10s} " +
                  " ".join(f"{q:>16s}" for q in QUANTITIES))
        print(header)
        print(f"  {'pred':10s} " +
              " ".join(f"{100*pred[q]:>15.2f}%" for q in QUANTITIES))
        for name in ("les", "f32"):
            cells = []
            for q in QUANTITIES:
                e = np.asarray(errs[name][q])
                rse = math.sqrt(float(np.mean(e**2)))
                bias = float(e.mean())
                sem = float(e.std(ddof=1) / math.sqrt(len(e)))
                cells.append(f"{100*rse:>7.2f}/{100*bias:>+6.2f}%")
                if name == "les":
                    if abs(bias) > worst_bias[0]:
                        worst_bias = (abs(bias), f"{label}:{q}")
                    if pred[q] > 0 and rse / pred[q] > 1 + worst_gap[0]:
                        worst_gap = (rse / pred[q] - 1, f"{label}:{q}")
            print(f"  {name:10s} " + " ".join(f"{c:>16s}" for c in cells))
        e = errs["les"]

        def cell(q):
            rse = math.sqrt(float(np.mean(np.asarray(e[q]) ** 2)))
            return f"{100*rse:.1f} ({100*pred[q]:.1f})"

        latex.append(
            f"{label} & {alpha:g}/{beta:g}/{jacc:g} & "
            f"{cell('inter')} & {cell('diffA')} & {cell('diffB')} & "
            f"{cell('jacc')} \\\\")

    print("\nworst LES |RBias| =", f"{100*worst_bias[0]:.2f}%",
          "at", worst_bias[1])
    print("worst LES RSE/pred - 1 =", f"{100*worst_gap[0]:.1f}%",
          "at", worst_gap[1])
    print("\nLaTeX rows (LES; measured, prediction in parentheses):")
    for row in latex:
        print(row)

    path = save_result(
        "set-operations-scenarios",
        {"m": args.m, "b": args.b, "trials": args.trials,
         "universe_seed": args.universe_seed, "v_max": vmax,
         "total_w": TOTAL_W, "n_per_region": args.n_per_region,
         "scenarios": {s[0]: {"alpha": s[1], "beta": s[2], "jacc": s[3]}
                       for s in SCENARIOS}},
        raw,
    )
    print(f"raw results -> {path}")


if __name__ == "__main__":
    main()
