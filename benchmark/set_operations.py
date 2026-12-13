#!/usr/bin/env python3
"""Set-operation accuracy: union, intersection, difference, weighted Jaccard.

Two weighted streams share a common part C; each has an exclusive part.
Sketches are built independently with the same seeds, then we estimate:
  union         from the MERGED sketch (exercises mergeability end to end),
  Jaccard       as J = max{0, 1 - alpha^ - beta^} (win-statistic inversion),
  intersection  as J_hat * union_hat,
  difference    as alpha^ * union_hat (the paper's win route).

Reports RSE per quantity for shifted LogExpSketch(b, v_max) at several b
and for a float32 full-precision reference, next to the predictions of
the two-set accuracy lemma: 1/sqrt((m-2)) for the union, 1/sqrt(J m) for
the intersection, 1/sqrt(alpha m) for the difference, and
sqrt((1-J)/(m J)) for the Jaccard. Prints a LaTeX table body and stores
raw per-trial errors in results/set-operations-synthetic.json.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from weighted_cardinality_estimation import (
    FastExpSketch,
    FastExpSketchFloat32,
    LogExpSketch,
    stat,
)

from les_grid import guideline_v_max
from results_io import save_result


def build_universe(n_common: int, n_excl: int, seed: int):
    rng = np.random.default_rng(seed)
    def part(prefix, n):
        elems = [f"{prefix}{i}" for i in range(n)]
        weights = rng.uniform(1.0, 10.0, size=n).tolist()
        return elems, weights
    C = part("c", n_common)
    A = part("a", n_excl)
    B = part("b", n_excl)
    return C, A, B


def float_difference(skA, skB, est_union: float) -> float:
    """Continuous-route difference for float-register sketches: the
    fraction of positions where A's register is strictly smaller (A wins)
    times the union estimate (ExpSketch's CoU estimator)."""
    ra = np.asarray(skA.get_registers())
    rb = np.asarray(skB.get_registers())
    return float(np.mean(ra < rb)) * est_union


def run_config(make, C, A, B, trials: int) -> dict:
    (ce, cw), (ae, aw), (be, bw) = C, A, B
    WC, WA_x, WB_x = sum(cw), sum(aw), sum(bw)
    true = {
        "union": WC + WA_x + WB_x,
        "inter": WC,
        "diff": WA_x,                      # |A \ B|_w
        "jacc": WC / (WC + WA_x + WB_x),
    }
    errs = {k: [] for k in true}
    for s in range(trials):
        skA = make(s); skA.add_many(ce + ae, cw + aw)
        skB = make(s); skB.add_many(ce + be, cw + bw)
        skU = make(s); skU.add_many(ce + ae, cw + aw)   # clone of A by construction
        skU.merge(skB)
        est_union = skU.estimate()
        if hasattr(skA, "jaccard_corrected"):
            j_hat = skA.jaccard_corrected(skB)
            est_diff = skA.estimate_difference(skB)
        else:
            j_hat = skA.jaccard_struct(skB)
            est_diff = float_difference(skA, skB, est_union)
        est_inter = j_hat * est_union
        for k, est in [("union", est_union), ("inter", est_inter),
                       ("diff", est_diff), ("jacc", j_hat)]:
            errs[k].append(est / true[k] - 1.0)
    out = {k: stat.compute_rse(v) for k, v in errs.items()}
    out["true"] = true
    out["errors"] = errs
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=int, default=1024)
    ap.add_argument("--common", type=int, default=1000)
    ap.add_argument("--excl", type=int, default=750)
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--universe-seed", type=int, default=0)
    args = ap.parse_args()

    C, A, B = build_universe(args.common, args.excl, args.universe_seed)
    m = args.m
    vmax = guideline_v_max(m)

    # Both float widths are measured: at equal m they should agree, which
    # makes the choice of float reference irrelevant to the comparison.
    configs = [
        ("LES $b{=}6$", lambda s: LogExpSketch(m, s, b=6, v_max=vmax)),
        ("LES $b{=}8$", lambda s: LogExpSketch(m, s, b=8, v_max=vmax)),
        ("LES $b{=}10$", lambda s: LogExpSketch(m, s, b=10, v_max=vmax)),
        ("LES $b{=}12$", lambda s: LogExpSketch(m, s, b=12, v_max=vmax)),
        ("FES [f32]", lambda s: FastExpSketchFloat32(m, seed=s)),
        ("FES [f64]", lambda s: FastExpSketch(m, seed=s)),
    ]

    print(f"m={m}, |C|={args.common}, |A\\B|=|B\\A|={args.excl}, "
          f"trials={args.trials}, v_max={vmax:g}")
    header = f"{'config':<28} {'union%':>7} {'inter%':>7} {'diff%':>7} {'Jw%':>7}"
    print(header); print("-" * len(header))
    rows = []
    raw = {}
    for name, make in configs:
        r = run_config(make, C, A, B, args.trials)
        print(f"{name:<28} {100*r['union']:>7.2f} {100*r['inter']:>7.2f} "
              f"{100*r['diff']:>7.2f} {100*r['jacc']:>7.2f}")
        rows.append((name, r))
        raw[name] = r["errors"]

    true = rows[0][1]["true"]
    jw = true["jacc"]
    alpha = true["diff"] / true["union"]
    pred = {
        "union": 1 / math.sqrt(m - 2),
        "inter": 1 / math.sqrt(jw * m),
        "diff": 1 / math.sqrt(alpha * m),
        "jacc": math.sqrt((1 - jw) / (m * jw)),
    }
    print(f"{'lemma prediction':<28} {100*pred['union']:>7.2f} "
          f"{100*pred['inter']:>7.2f} {100*pred['diff']:>7.2f} "
          f"{100*pred['jacc']:>7.2f}")
    print(f"\ntrue J_w = {jw:.3f}, alpha = {alpha:.3f}")

    print("\nLaTeX rows (measured, prediction in the last data row):")
    for name, r in rows:
        print(f"{name} & {100*r['union']:.1f} & {100*r['inter']:.1f} & "
              f"{100*r['diff']:.1f} & {100*r['jacc']:.1f} \\\\")
    print(f"prediction & {100*pred['union']:.1f} & {100*pred['inter']:.1f} & "
          f"{100*pred['diff']:.1f} & {100*pred['jacc']:.1f} \\\\")

    path = save_result(
        "set-operations-synthetic",
        {"m": m, "common": args.common, "excl": args.excl,
         "trials": args.trials, "universe_seed": args.universe_seed,
         "v_max": vmax, "true": true, "alpha": alpha, "predictions": pred},
        raw,
    )
    print(f"raw results -> {path}")


if __name__ == "__main__":
    main()
