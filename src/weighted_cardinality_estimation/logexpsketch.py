"""LogExpSketch: one sketch, many configurations.

This is the paper's view of the code base: a single algorithm whose variants
differ only in arguments, written LogExpSketch(...) with configuration flags.
Since the C++ unification there is also literally one implementation
underneath (``_core.LogExpSketchCpp``).

    grid        exactly one of:
                  k=...          geometric grid with ratio k (Sections 3-4)
                  delta=...      grid set at the paper's k-guideline bound for a
                                 target clamping probability delta (Section 4)
                  v_max=...      expert/low-level alternative: grid set by
                                 bit width and dynamic range
    b           bits per register (required)
    shift       store registers relative to a shared offset (default:
                False on the k-grid, True on the delta and v_max grids)

The paper's final variant is LogExpSketch(delta, shift): given a register width
b and a clamping probability delta, the grid ratio is set at the bound of
the k-guideline condition (Section 4 of the paper),
ln k = ln(m*(m-1)/delta) / (2^b - 1), which is what
delta=... builds (equivalently v_max = sqrt(m*(m-1)/delta)).

The quantizer is always the floor of the log, R = floor(-log X): a register
stores the grid point just above the variate. QSketch (Qi et al., KDD 2024)
is the corner case LogExpSketch(k=2, b=8) estimated with Newton iteration
(estimate_newton_cold/warm); estimate() is the closed-form direct estimator.
"""

from __future__ import annotations

import math

from ._core import LogExpSketchCpp  # pyright: ignore[reportMissingImports]

__all__ = ["LogExpSketch", "k_guideline", "v_max_guideline"]


def k_guideline(m: int, b: int, delta: float = 1e-8) -> float:
    """Smallest safe grid ratio k for the shifted k-grid (the paper's
    k-guideline condition, Section 4).

    Guarantees register spread fits in b bits with probability 1 - delta.
    """
    k = (m * (m - 1) / delta) ** (1.0 / (2**b - 1))
    return max(k, 1.05)


def v_max_guideline(m: int, delta: float = 1e-8, margin: float = 10.0) -> float:
    """Safe dynamic range v_max for the shifted grid.

    Low-level helper kept for the benchmark and figure scripts, which
    overprovision the window by `margin` (default 10x) exactly as the
    paper's experiment descriptions state. The preferred front door is
    LogExpSketch(..., b=..., delta=...), which sets the grid exactly at
    the paper's k-guideline bound (Section 4).
    """
    return margin * m / math.sqrt(delta)


def LogExpSketch(
    m: int,
    seed: int,
    *,
    k: float | None = None,
    v_max: float | None = None,
    delta: float | None = None,
    b: int | None = None,
    shift: bool | None = None,
    rng_engine=None,
) -> LogExpSketchCpp:
    """Build a LogExpSketch in the requested configuration (see module doc)."""
    if sum(arg is not None for arg in (k, v_max, delta)) != 1:
        raise ValueError(
            "specify exactly one grid: ratio k=..., clamping probability "
            "delta=..., or range v_max=... (each with b)"
        )
    if b is None:
        raise ValueError("b (bits per register) is required")
    extra = {} if rng_engine is None else {"rng_engine": rng_engine}

    if k is not None:  # -- k-grid (Sections 3-4) ------------------------------
        shift = False if shift is None else shift
        return LogExpSketchCpp.with_ratio(
            m=m, seed=seed, amount_bits=b, k=k, shifted=shift, **extra
        )

    if delta is not None:  # -- (delta, shift): the final variant (Section 4) --
        if not 0.0 < delta < 1.0:
            raise ValueError("delta must be in (0, 1)")
        # Grid at the k-guideline bound (Section 4): ln k = ln(m*(m-1)/delta) / (2^b - 1),
        # passed to the C++ core through its low-level range parameter.
        v_max = math.sqrt(m * (m - 1) / delta)

    # -- range grid: low-level v_max=..., or the delta path above ---------------
    shift = True if shift is None else shift
    return LogExpSketchCpp.with_range(
        m=m, seed=seed, amount_bits=b, v_max=v_max, shifted=shift, **extra
    )
