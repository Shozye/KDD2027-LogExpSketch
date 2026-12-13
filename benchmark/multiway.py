"""Multiway Venn-region estimation on LogExpSketches.

Implements the paper's Algorithm "A set expression over p LogExpSketches"
(cumulative-win reconstruction, Section "Extension to Multiple Sets"):

  1. histogram of the argmax sets L_j over the register positions,
  2. cumulative win fractions W_C = |{j : L_j subset of C}| / m via a
     subset-sum (zeta) transform,
  3. exact inversion G_C = c_k(W_C) with the cancellation-free c_k,
  4. Moebius inversion to the region shares rho~_S,
  5. expression estimate Lambda_U * sum of the selected shares.

Region labels are bit masks: bit i set  <=>  the region lies in sketch i.
Pure Python/NumPy on the exposed registers; p is expected to be small.
"""

from __future__ import annotations

import math

import numpy as np


def absolute_indices(sketches) -> np.ndarray:
    """(p, m) array of absolute register indices D_j + omega."""
    return np.stack(
        [np.asarray(s.get_registers(), dtype=np.int64) + s.get_base()
         for s in sketches]
    )


def argmax_histogram(sketches) -> np.ndarray:
    """N[A] = number of positions whose argmax set has bit mask A."""
    Z = absolute_indices(sketches)
    p, m = Z.shape
    zmax = Z.max(axis=0)
    masks = np.zeros(m, dtype=np.int64)
    for i in range(p):
        masks |= (Z[i] == zmax).astype(np.int64) << i
    return np.bincount(masks, minlength=1 << p).astype(float)


def subset_sums(v: np.ndarray, p: int) -> np.ndarray:
    """Zeta transform: out[C] = sum over A subset of C of v[A]."""
    v = v.copy()
    for i in range(p):
        bit = 1 << i
        idx = np.arange(1 << p)
        sel = (idx & bit).astype(bool)
        v[sel] += v[idx[sel] ^ bit]
    return v


def invert_subset_sums(v: np.ndarray, p: int) -> np.ndarray:
    """Moebius transform, the inverse of subset_sums."""
    v = v.copy()
    for i in range(p):
        bit = 1 << i
        idx = np.arange(1 << p)
        sel = (idx & bit).astype(bool)
        v[sel] -= v[idx[sel] ^ bit]
    return v


def c_k(w, lnk: float):
    """Exact win inversion (k - k^(1-w)) / (k - 1), cancellation-free.

    Accepts a scalar or an array; the array form keeps the lattice pass at
    O(p 2^p) machine operations instead of 2^p Python calls, which matters
    once p is large enough for that term to dominate the register scan.
    """
    return np.exp((1.0 - w) * lnk) * np.expm1(w * lnk) / np.expm1(lnk)


def region_shares(sketches) -> np.ndarray:
    """rho~[A] for every region mask A (rho~[0] = 0); sums to one."""
    p = len(sketches)
    lnk = sketches[0].get_log_ratio()
    N = argmax_histogram(sketches)
    m = N.sum()
    H = subset_sums(N, p)                      # H[C] = #{j : L_j subset C}
    full = (1 << p) - 1
    G = c_k(H / m, lnk)
    G[0] = 0.0                                 # boundary values are exact
    G[full] = 1.0
    return invert_subset_sums(G, p)


def estimate_union(sketches) -> float:
    """Direct estimate on the merged registers, without mutating inputs."""
    s0 = sketches[0]
    lnk = s0.get_log_ratio()
    phase = s0.get_phase()
    zmax = absolute_indices(sketches).max(axis=0)
    values = np.exp(-(zmax - phase) * lnk)
    m = zmax.size
    return (math.exp(lnk) - 1.0) * m / (lnk * float(values.sum()))


def estimate_expression(sketches, in_expression) -> float:
    """Weighted cardinality of a set expression.

    in_expression(mask) -> bool says whether the Venn region with the
    given bit mask belongs to the expression.
    """
    rho = region_shares(sketches)
    p = len(sketches)
    share = sum(rho[A] for A in range(1, 1 << p) if in_expression(A))
    return share * estimate_union(sketches)
