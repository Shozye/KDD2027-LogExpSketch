#!/usr/bin/env python3
"""Validate the multiway cumulative-win reconstruction (register model).

Paper: the multiway theorem (Section "Extension to Multiple Sets").
For p = 3 sets, every nonempty region mask S carries an independent
sample X_S ~ Exp(rho_S), sketch i keeps the quantized minimum over the
masks containing i, and the argmax-set histogram yields cumulative win
fractions W_C = P[L_j subset C]. The reconstruction

    G_C = c_r(W_C),   rho~ = Moebius(G)

must return nearly unbiased region shares, and the expression estimate
must have RSE close to sqrt(rho_F (1 - rho_F) / m) (share only; the
union factor is exercised in multiway_expression.py).

Checks (non-zero exit on failure), at the paper's b=8 cell width:
  1. |E[rho~_S] - rho_S| <= 3 SEM + 0.002 for every region S;
  2. RSE of rho~_F for F = {S1-only, S1&S2} within 1.25x of the
     multinomial prediction.

Usage:
  python benchmark/multiway_reconstruction_check.py [--trials 400]
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys

import numpy as np

from multiway import c_k, invert_subset_sums, subset_sums

P = 3
RHO = np.zeros(1 << P)
RHO[0b001], RHO[0b010], RHO[0b100] = 0.20, 0.15, 0.15
RHO[0b011], RHO[0b101], RHO[0b110] = 0.10, 0.10, 0.10
RHO[0b111] = 0.20
F_MASKS = (0b001, 0b011)
LNR = 0.145  # the b = 8 cell width used throughout the paper


def one_trial(m: int, rng) -> np.ndarray:
    samples = np.full((1 << P, m), np.inf)
    for mask in range(1, 1 << P):
        if RHO[mask] > 0:
            samples[mask] = rng.exponential(1.0 / RHO[mask], m)
    phase = rng.random(m)
    R = np.empty((P, m))
    for i in range(P):
        masks_i = [S for S in range(1, 1 << P) if S >> i & 1]
        V = np.min(samples[masks_i], axis=0)
        R[i] = np.floor(-np.log(V) / LNR + phase)
    zmax = R.max(axis=0)
    lead = np.zeros(m, dtype=np.int64)
    for i in range(P):
        lead |= (R[i] == zmax).astype(np.int64) << i
    N = np.bincount(lead, minlength=1 << P).astype(float)
    H = subset_sums(N, P)
    full = (1 << P) - 1
    G = np.empty(1 << P)
    G[0], G[full] = 0.0, 1.0
    for C in range(1, full):
        G[C] = c_k(H[C] / m, LNR)
    return invert_subset_sums(G, P)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--m", type=int, default=1024)
    args = ap.parse_args()
    rng = np.random.default_rng(3)

    est = np.array([one_trial(args.m, rng) for _ in range(args.trials)])
    ok = True

    print(f"1) region-share bias (m={args.m}, lnr={LNR}, {args.trials} trials):")
    for S in range(1, 1 << P):
        mean = est[:, S].mean()
        sem = est[:, S].std(ddof=1) / math.sqrt(args.trials)
        dev = mean - RHO[S]
        flag = "" if abs(dev) <= 3 * sem + 0.002 else "  <-- FAIL"
        ok &= abs(dev) <= 3 * sem + 0.002
        print(f"   S={S:03b}: mean={mean:.4f}  true={RHO[S]:.2f}  "
              f"dev={dev:+.4f} (SEM {sem:.4f}){flag}")

    rho_F = sum(RHO[S] for S in F_MASKS)
    share_F = est[:, list(F_MASKS)].sum(axis=1)
    rse = math.sqrt(float(np.mean((share_F / rho_F - 1.0) ** 2)))
    pred = math.sqrt(rho_F * (1 - rho_F) / args.m) / rho_F
    flag = "" if rse <= 1.25 * pred else "  <-- FAIL"
    ok &= rse <= 1.25 * pred
    print(f"2) expression share F={sorted(F_MASKS)}: RSE={100*rse:.2f}%  "
          f"multinomial={100*pred:.2f}%{flag}")

    if not ok:
        print("CHECK FAILED"); sys.exit(1)
    print("CHECK PASSED: cumulative-win reconstruction is unbiased and "
          "multinomial-rate at the paper's cell width.")


if __name__ == "__main__":
    main()
