#!/usr/bin/env python3
"""Validate the win-statistic correction for quantized set operations.

Paper: the tie-bias theorem (Section "Bias Correction for Two Sets") and
the inversion c_k. Register model with common seeds: register pair
(min(X,Y), min(X,Z)) with X ~ Exp(J*L) shared and Y ~ Exp(alpha*L),
Z ~ Exp(beta*L) independent. On the geometric grid with ratio r the win
probability is, up to a tiny log-periodic term,

  E[W_A] = ln( r / (alpha + (1-alpha) r) ) / ln r,

inverted exactly by c_r(w) = (r - r^(1-w)) / (r - 1) (evaluated in the
cancellation-free expm1 form). The corrected Jaccard estimator is
J = max{0, 1 - c_r(W_A) - c_r(W_B)}.

Checks (non-zero exit on failure):
  1. the win closed form matches MC win rates to < 1e-3 (all tested J, r);
  2. the corrected Jaccard attains <= 1.15x the MinHash-optimal RSE
     at b = 8 for J in {0.2, 0.41, 0.8} at m = 1024 (register model);
  3. the same through the real sketch (jaccard_corrected), b=8 and b=6.

Usage:
  python benchmark/tie_correction_check.py [--trials 600]
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

from weighted_cardinality_estimation import LogExpSketch, v_max_guideline

VMAX = 1.024e8  # v_max guideline at m = 1024


def win_closed_form(al: float, r: float) -> float:
    return math.log(r / (al + (1.0 - al) * r)) / math.log(r)


def c_r(w: float, lnr: float) -> float:
    """Exact inversion (r - r^(1-w)) / (r - 1), cancellation-free."""
    return math.exp((1.0 - w) * lnr) * math.expm1(w * lnr) / math.expm1(lnr)


def mc_win_rate(c, a, b, lnr, n, rng):
    X = rng.exponential(1 / c, n)
    Y = rng.exponential(1 / a, n)
    Z = rng.exponential(1 / b, n)
    RA = np.floor(np.log(np.minimum(X, Y)) / lnr)
    RB = np.floor(np.log(np.minimum(X, Z)) / lnr)
    # In this script's sign convention the sketch of A wins at a position
    # when RA < RB (its value is smaller).
    return float(np.mean(RA < RB))


def corrected_rse(c, a, b, lnr, m, trials, rng):
    U = a + b + c
    J = c / U
    errs = []
    for _ in range(trials):
        X = rng.exponential(1 / c, m)
        Y = rng.exponential(1 / a, m)
        Z = rng.exponential(1 / b, m)
        RA = np.floor(np.log(np.minimum(X, Y)) / lnr)
        RB = np.floor(np.log(np.minimum(X, Z)) / lnr)
        WA = float(np.mean(RA < RB))
        WB = float(np.mean(RB < RA))
        Jc = max(0.0, 1.0 - c_r(WA, lnr) - c_r(WB, lnr))
        errs.append(Jc / J - 1)
    return math.sqrt(float(np.mean(np.square(errs)))), math.sqrt((1 - J) / (m * J))


def corrected_rse_sketch(J, alpha, beta, m, b, trials):
    """RSE of jaccard_corrected() through the real sketch (not the register model).

    Streams follow the controlled setting of Section 6: n_shared common
    elements plus exclusive tails, weights Uniform(1, 10), scaled so the
    mass shares match (J, alpha, beta).
    """
    vmax = v_max_guideline(m)
    n_sh, n_ex = 1000, 750
    errs = []
    for s in range(trials):
        rng = np.random.default_rng(s + 50_000)
        wgt = rng.uniform(1, 10, n_sh + 2 * n_ex)
        w_sh = wgt[:n_sh] * (J / wgt[:n_sh].sum())
        w_a = wgt[n_sh:n_sh + n_ex] * (alpha / wgt[n_sh:n_sh + n_ex].sum())
        w_b = wgt[n_sh + n_ex:] * (beta / wgt[n_sh + n_ex:].sum())
        a = LogExpSketch(m, s, b=b, v_max=vmax)
        b_sk = LogExpSketch(m, s, b=b, v_max=vmax)
        for i in range(n_sh):
            a.add(f"s{i}", w_sh[i]); b_sk.add(f"s{i}", w_sh[i])
        for i in range(n_ex):
            a.add(f"a{i}", w_a[i]); b_sk.add(f"b{i}", w_b[i])
        errs.append(a.jaccard_corrected(b_sk) / J - 1.0)
    return math.sqrt(float(np.mean(np.square(errs)))), math.sqrt((1 - J) / (m * J))


def check_sketch(trials):
    print("3) jaccard_corrected() through the real sketch:")
    ok = True
    cases = [
        # (J, alpha, beta, m, b)
        (0.41, 0.295, 0.295, 1024, 8),
        (0.80, 0.10, 0.10, 1024, 8),
        (0.41, 0.295, 0.295, 1024, 6),
        (0.41, 0.295, 0.295, 400, 8),
        (0.20, 0.40, 0.40, 400, 8),
    ]
    for J, al, be, m, b in cases:
        rse, opt = corrected_rse_sketch(J, al, be, m, b, trials)
        tol = 1.30 if b <= 6 else 1.15
        flag = "" if rse <= tol * opt else "  <-- FAIL"
        ok &= rse <= tol * opt
        print(f"   m={m} b={b} J={J:.2f}: corrected RSE={100*rse:.2f}%  "
              f"optimal={100*opt:.2f}%{flag}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=600)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    ok = True

    print("1) win closed form vs MC win rate (n = 2e7 samples each):")
    for (c, a, b) in ((4.1, 2.95, 2.95), (8, 1, 1), (4, 5, 1), (1e-4, 5, 5)):
        U = a + b + c
        for lnr in (0.036, 0.145, 0.586):
            W_mc = mc_win_rate(c, a, b, lnr, 20_000_000, rng)
            W_th = win_closed_form(a / U, math.exp(lnr))
            flag = "" if abs(W_mc - W_th) < 1e-3 else "  <-- FAIL"
            ok &= abs(W_mc - W_th) < 1e-3
            print(f"   J={c/U:.2f} lnr={lnr:.3f}: MC={W_mc:.5f} formula={W_th:.5f}{flag}")

    print("2) corrected Jaccard (1 - c(WA) - c(WB)) at b=8, m=1024:")
    lnr8 = 2 * math.log(VMAX) / (2 ** 8 - 1)
    for (c, a, b) in ((4.1, 2.95, 2.95), (8, 1, 1), (2, 4, 4)):
        rse, opt = corrected_rse(c, a, b, lnr8, 1024, args.trials, rng)
        flag = "" if rse <= 1.15 * opt else "  <-- FAIL"
        ok &= rse <= 1.15 * opt
        print(f"   J={c/(a+b+c):.2f}: corrected RSE={100*rse:.2f}%  optimal={100*opt:.2f}%{flag}")

    ok &= check_sketch(args.trials)

    if not ok:
        print("CHECK FAILED"); sys.exit(1)
    print("CHECK PASSED: win closed form exact to <1e-3; corrected Jaccard "
          "optimal-rate at b=8, in the register model and in the real sketch.")


if __name__ == "__main__":
    main()
