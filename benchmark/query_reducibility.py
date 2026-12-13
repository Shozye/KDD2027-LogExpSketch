#!/usr/bin/env python3
"""Symbolic check that a multiway set expression is truly multiway.

A p-set expression, given as the set of included Venn-region masks
(bit i-1 of a mask = membership in S_i), is *binary-reducible* when it
can be answered by a SINGLE application of the two-set machinery: pick
C, D (nonempty subsets of [p]), merge the input sketches into U_C and
U_D, and estimate a set combination of U_C and U_D, i.e. a union of
the three visible blocks

    U_C \\ U_D,   U_D \\ U_C,   U_C n U_D

(complement only relative to U_C u U_D; masks disjoint from C u D are
invisible to that pair). Such a query is a weak test of the multiway
theorem because the two-set lemma already covers it directly.

The multiway experiments call `assert_truly_multiway` before running
(consistency rule: check the query symbolically before spending CPU).

Usage (self-test):
  python benchmark/query_reducibility.py
"""

from __future__ import annotations

from itertools import combinations


def _touches(mask: int, C: frozenset[int]) -> bool:
    return any(mask >> (i - 1) & 1 for i in C)


def _touch_bitsets(p: int):
    """Region bitsets: bit idx[A] of tv[C] is set iff region A meets C.

    Regions are indexed 0..2^p-2 for masks 1..2^p-1, and a set of regions
    is one Python integer. Testing a single query then costs 4^p cheap
    integer operations instead of enumerating every expressible query,
    which is what makes p >= 7 feasible.
    """
    regions = range(1, 1 << p)
    idx = {A: i for i, A in enumerate(regions)}
    tv = []
    for C in regions:
        bits = 0
        for A in regions:
            if A & C:
                bits |= 1 << idx[A]
        tv.append(bits)
    return tv, idx


def binary_expressible_queries(p: int) -> set[frozenset[int]]:
    """All nonempty queries answerable by one two-sketch set combination."""
    masks = range(1, 2**p)
    subsets = [frozenset(c) for r in range(1, p + 1)
               for c in combinations(range(1, p + 1), r)]
    out: set[frozenset[int]] = set()
    for C in subsets:
        for D in subsets:
            only_c = frozenset(m for m in masks
                               if _touches(m, C) and not _touches(m, D))
            only_d = frozenset(m for m in masks
                               if _touches(m, D) and not _touches(m, C))
            both = frozenset(m for m in masks
                             if _touches(m, C) and _touches(m, D))
            blocks = (only_c, only_d, both)
            for r in range(1, 4):
                for combo in combinations(blocks, r):
                    out.add(frozenset().union(*combo))
    out.discard(frozenset())
    return out


def is_binary_reducible(f_masks, p: int) -> bool:
    """Targeted test: is THIS query one two-sketch set combination?

    With t_C the regions met by C, the seven block unions are exactly the
    nonempty set combinations of t_C and t_D, so the whole search is a
    scan over ordered pairs (C, D).
    """
    tv, idx = _touch_bitsets(p)
    full = (1 << len(idx)) - 1
    f = 0
    for A in f_masks:
        f |= 1 << idx[A]
    if f == 0:
        return False
    for tc in tv:
        for td in tv:
            if f in (tc, td, tc | td, tc & td, tc & (full ^ td),
                     td & (full ^ tc), tc ^ td):
                return True
    return False


def assert_truly_multiway(f_masks, p: int, expr: str = "") -> None:
    if is_binary_reducible(f_masks, p):
        raise SystemExit(
            f"query {expr or sorted(f_masks)} is binary-reducible: one "
            f"two-sketch query answers it, so it does not test the "
            f"multiway theorem. Pick a different expression.")


def _self_test() -> None:
    # example of a reducible query: (S1\S3) u (S1nS2n~S3) reduces to S1\S3
    assert is_binary_reducible({0b001, 0b011}, 3)
    # Turnover query ((S1nS2)\S3) u (S3\(S1uS2)): truly multiway
    assert not is_binary_reducible({0b011, 0b100}, 3)
    # single regions: {S1nS2 without S3} needs 3 sketches, S3-only does not
    assert not is_binary_reducible({0b011}, 3)
    assert is_binary_reducible({0b100}, 3)

    # the targeted test must agree with the exhaustive census: every query
    # at p<=3, a deterministic sample at p=4 (32767 queries is too slow)
    for p, stride in ((2, 1), (3, 1), (4, 37)):
        census = binary_expressible_queries(p)
        for q in range(1, 2 ** (2**p - 1), stride):
            combo = [A for A in range(1, 1 << p) if q >> (A - 1) & 1]
            assert is_binary_reducible(combo, p) == (frozenset(combo) in census)

    # the two families used by the p-sweep: intersection of all p sets and
    # "in exactly one set". Both collapse to a two-set query only at p=2.
    for p in range(2, 7):
        every = {(1 << p) - 1}
        unique = {1 << i for i in range(p)}
        assert is_binary_reducible(every, p) == (p == 2)
        assert is_binary_reducible(unique, p) == (p == 2)

    n_all = 2 ** (2**3 - 1) - 1
    n_red = sum(1 for q in binary_expressible_queries(3))
    print(f"self-test OK: p=3 has {n_all} nonempty queries, "
          f"{n_red} binary-reducible, {n_all - n_red} truly multiway; "
          f"targeted test agrees with the census for p<=4")


if __name__ == "__main__":
    _self_test()
