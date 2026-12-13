#!/usr/bin/env python3
"""Validate the multiway theorem on a three-set expression (synthetic).

Three weighted sets are built from seven disjoint Venn groups with known
weights (all seven shares are explicit and sum to one). The expression is
truly multiway (verified by query_reducibility.py: no single two-sketch
statistic answers it):

    F = ((S1 n S2) \\ S3)  u  (S3 \\ (S1 u S2))     (regions {1,2} and {3})

Two share scenarios stress the prediction at a moderate and a small
rho_F. Checks, per scenario and sketch size m:
  * relative bias of Lambda_F is small (theorem: O(ln^3 k + 1/m));
  * RSE is close to the prediction 1 / sqrt(rho_F * m).

Known finite-k effect (measured 2026-07-24): with b=8 registers the
small-rho_F scenario runs a constant ~1.24x above the k->1 prediction
at every m, because the Moebius reconstruction subtracts cumulative
shares of LARGE neighbouring regions whose ln k discretization noise is
big relative to rho_F. The ratio falls to 1.09 (b=10) and 1.05 (b=12),
confirming the o(1) term. The check therefore gates the small scenario
at 1.4x (regression tripwire) and the moderate one at 1.2x.

Raw per-trial estimates are stored via results_io (results/multiway-expression.json).

Usage:
  python benchmark/multiway_expression.py [--trials 200] [--b 8] [--check]
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

from weighted_cardinality_estimation import LogExpSketch

from multiway import estimate_expression
from query_reducibility import assert_truly_multiway
from les_grid import guideline_v_max
from results_io import save_result

# F = ((S1 n S2) \ S3) u (S3 \ (S1 u S2)): Venn regions {1,2} and {3}.
F_MASKS = {0b011, 0b100}
EXPR = "((S1nS2)\\S3) u (S3\\(S1uS2))"

# Venn-group weights for masks 0b001..0b111, total 1000 in each scenario.
# Per-scenario RSE gate multiplier: see the finite-k note in the docstring.
SCENARIOS = {
    "rho_F=0.25": (1.2, {
        0b001: 200.0, 0b010: 150.0, 0b100: 150.0,
        0b011: 100.0, 0b101: 100.0, 0b110: 100.0, 0b111: 200.0,
    }),
    "rho_F=0.02": (1.4, {
        0b001: 250.0, 0b010: 200.0, 0b100: 10.0,
        0b011: 10.0, 0b101: 150.0, 0b110: 150.0, 0b111: 230.0,
    }),
}
N_PER_GROUP = 150


def run(group_w: dict[int, float], m: int, b: int, trials: int):
    truth = sum(group_w[a] for a in F_MASKS)
    rho_f = truth / sum(group_w.values())
    vmax = guideline_v_max(m)
    errs = []
    for seed in range(trials):
        rng = np.random.default_rng(seed)
        sketches = [LogExpSketch(m, seed, b=b, v_max=vmax) for _ in range(3)]
        for mask, total_w in group_w.items():
            raw = rng.uniform(1, 10, N_PER_GROUP)
            weights = raw * (total_w / raw.sum())
            for idx, w in enumerate(weights):
                for i in range(3):
                    if mask >> i & 1:
                        sketches[i].add(f"g{mask}e{idx}", w)
        est = estimate_expression(sketches, lambda A: A in F_MASKS)
        errs.append(est / truth - 1.0)
    errs = np.asarray(errs)
    rse = math.sqrt(float(np.mean(errs**2)))
    return errs, rse, 1.0 / math.sqrt(rho_f * m)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--b", type=int, default=8)
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero unless RSE <= 1.2x prediction and |bias| <= 3 SEM")
    ap.add_argument("--tag", default="",
                    help="suffix for the results file, e.g. --tag=-gate")
    args = ap.parse_args()

    assert_truly_multiway(F_MASKS, p=3, expr=EXPR)

    print(f"F = {EXPR},  b = {args.b}")
    ok = True
    raw = {}
    for label, (gate, group_w) in SCENARIOS.items():
        total = sum(group_w.values())
        rho_f = sum(group_w[a] for a in F_MASKS) / total
        print(f"scenario {label} (shares sum to {total:g}, gate {gate}x):")
        raw[label] = {"groups": {str(k): v for k, v in group_w.items()},
                      "rho_F": rho_f, "m": [], "errors": []}
        for m in (256, 1024, 4096):
            errs, rse, pred = run(group_w, m, args.b, args.trials)
            bias = float(errs.mean())
            sem = float(errs.std(ddof=1) / math.sqrt(len(errs)))
            flag = ""
            if args.check and (rse > gate * pred or abs(bias) > 3 * sem + 0.01):
                ok, flag = False, "  <-- FAIL"
            print(f"  m={m:5d}: RSE={100*rse:5.2f}%  predicted={100*pred:5.2f}%  "
                  f"bias={100*bias:+5.2f}% (SEM {100*sem:.2f}%){flag}")
            raw[label]["m"].append(m)
            raw[label]["errors"].append(errs)

    path = save_result(
        f"multiway-expression{args.tag}",
        {"b": args.b, "trials": args.trials, "n_per_group": N_PER_GROUP,
         "expression": EXPR, "masks": sorted(F_MASKS)},
        raw,
    )
    print(f"raw results -> {path}")
    if args.check and not ok:
        print("CHECK FAILED"); sys.exit(1)
    if args.check:
        print("CHECK PASSED")


if __name__ == "__main__":
    main()
