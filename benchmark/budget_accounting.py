"""What a memory budget counts, shared by every budget experiment.

A sketch's footprint has two parts that grow with the register count:

  registers   the sketch itself: what is stored, merged and transmitted;
  scratch     the working memory of the fast-update framework of
              FastExpSketch, i.e. the two Fisher-Yates permutations,
              their undo log and the RNG state.

The scratch is NOT part of the sketch. Both permutations are the
identity (std::iota), so they carry no information about the stream,
they are restored after every element, and they are byte-identical for
every variant at the same register count -- measured at m=1024, all of
FES [f64], FES [f32], QSketch and every LogExpSketch configuration pay
exactly 2576 B for it. One buffer therefore serves any number of
sketches of the same size, while registers are paid per sketch.

Budgets in the paper consequently count the stored sketch: registers,
seeds and the handful of scalars (together under 80 B beyond the
registers, and constant in m). Including the shared scratch instead
would add the same per-register term to every method, which compresses
the differences between register representations without changing their
order.

Use `stored_bytes(sketch)` and `max_m_for_budget(make, budget)` so that
every table and figure applies the same rule.
"""

from __future__ import annotations

from weighted_cardinality_estimation import MemoryFlag

# MemoryFlag.TOTAL turns the remaining bits into exclusions, so this is
# "everything except the fast-update framework's working memory".
STORED = MemoryFlag.TOTAL | MemoryFlag.FISHER_YATES


def stored_bytes(sketch) -> int:
    """Footprint of the sketch itself, without the shared update scratch."""
    return sketch.memory_usage(STORED)


def max_m_for_budget(make, budget: int) -> int:
    """Largest register count whose stored footprint fits `budget` bytes.

    `make` takes (m, seed). The footprint is monotone in m.
    """
    # The search starts at two registers: one register carries no estimate
    # (the rate is 1/sqrt(m-2)), and the k-guideline grid is undefined
    # there, since its range sqrt(m(m-1)/delta) collapses to zero.
    mem = lambda mm: stored_bytes(make(mm, 0))
    if mem(2) > budget:
        return 0
    lo, hi = 2, 4
    while mem(hi) <= budget:
        hi *= 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mem(mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo
