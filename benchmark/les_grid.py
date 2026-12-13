"""The grid the paper says LogExpSketch uses.

Section 6 states that every LogExpSketch configuration fixes
delta = 1e-8 and takes k at the bound of the k-guideline. The C++ core
is driven by a range rather than by k, and the two are related by

    ln k = 2 ln(v_max) / (2^b - 1),   v_max = sqrt(m (m-1) / delta),

so `guideline_v_max` is exactly what LogExpSketch(..., delta=...) sets
up internally. The benchmarks call it instead of `v_max_guideline`,
which overprovisions the window by a factor of ten and therefore runs
on a coarser grid than the paper describes.
"""

from __future__ import annotations

import math

DELTA = 1.0e-8


def guideline_v_max(m: int, delta: float = DELTA) -> float:
    """Range at the k-guideline bound of Section 4."""
    return math.sqrt(m * (m - 1) / delta)
