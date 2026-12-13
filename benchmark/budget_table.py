#!/usr/bin/env python3
"""Main-text fixed-budget cardinality table.

At a fixed memory budget, every method takes the largest register count
m whose STORED footprint fits (see budget_accounting.py: registers and
seeds, not the update scratch shared by all variants), so m -- not
accuracy per register -- is what the budget buys. Beyond that
arithmetic, we measure the two things that are NOT implied by m:

  scale robustness  the same configuration is run at several stream
                    totals Lambda; a method whose window is fixed by
                    its format (float32, preselected QSketch) stops
                    producing a usable estimate outside it, while the
                    shifted LES grid follows the stream;
  query latency     the direct estimator versus QSketch's iteration.

We also derive, from the measured error constant c = RSE * sqrt(m-2),
the footprint each method needs to reach a target RSE. That converts
the modest error gap at one budget into the memory multiplier a user
actually pays, since memory scales as 1/RSE^2.

LES is shown at two widths b, all on the k-guideline grid of Section 4
(the delta front door, which is the rule the paper states), to
expose the bit-allocation trade-off: wider registers cost register
count but buy per-register precision, and at a fixed budget the two
nearly cancel, so cardinality accuracy is almost independent of b.

Raw per-trial errors and per-group query latencies go to
results/budget-table.json.

Usage:
  python benchmark/budget_table.py [--budget 4096] [--trials 400]
"""

from __future__ import annotations

import argparse
import math
import statistics
import time

import numpy as np

from weighted_cardinality_estimation import (
    FastExpSketch,
    FastExpSketchFloat32,
    LogExpSketch,
    MemoryFlag,
    QSketch,
    stat,
)

from results_io import save_result

# Out-of-window probes: past float32 and eight-bit QSketch (whose common
# window spans about 77 decades around 1), and deep enough to need most of
# float64's exponent range. The in-window scale of the table itself is
# --lambda; anything comfortably below 1e38 keeps every method inside its
# window, so the value is free to be a round one.
OUT_OF_WINDOW = (1.0e50, 1.0e200)
TARGET_RSE = 0.03
DELTA = 1.0e-8


def grid_penalty(k: float) -> float:
    """sqrt(c(k)), the factor quantization adds to the ExpSketch rate.

    Theorem "direct-variance" gives RSE = sqrt(c(k)/m) with
    c(k) = (k+1) ln k / (k-1) - 1, so the prediction the paper compares
    against is this factor over 1/sqrt(m-2). Deriving it from the grid
    each sketch actually uses keeps the table from drifting away from
    the theory, which a hand-entered constant cannot guarantee.
    """
    return 1.0 if k <= 1.0 else math.sqrt((k + 1.0) * math.log(k) / (k - 1.0) - 1.0)


def les_grid_ratio(m: int, b: int) -> float:
    """The k-guideline bound of Section 4: ln k = ln(m(m-1)/delta)/(2^b-1).

    This is the rule the experiment section states, and it is what
    LogExpSketch(..., delta=...) sets up internally.
    """
    return math.exp(math.log(m * (m - 1) / DELTA) / (2**b - 1))


def methods():
    """(label, b, grid_ratio, estimate_attr, make) rows, in table order.

    `grid_ratio` maps m to the grid ratio k, or is None for the float
    sketches, which do not quantize.
    """
    return [
        ("FES [f64]", 64, None, "estimate",
         lambda m, s: FastExpSketch(m, seed=s)),
        ("FES [f32]", 32, None, "estimate",
         lambda m, s: FastExpSketchFloat32(m, seed=s)),
        ("QS", 8, lambda m: 2.0, "estimate",
         lambda m, s: QSketch(m, seed=s, amount_bits=8)),
        ("LES", 6, lambda m: les_grid_ratio(m, 6), "estimate_direct",
         lambda m, s: LogExpSketch(m, s, b=6, delta=DELTA)),
        ("LES", 8, lambda m: les_grid_ratio(m, 8), "estimate_direct",
         lambda m, s: LogExpSketch(m, s, b=8, delta=DELTA)),
        ("LES", 10, lambda m: les_grid_ratio(m, 10), "estimate_direct",
         lambda m, s: LogExpSketch(m, s, b=10, delta=DELTA)),
    ]


from budget_accounting import max_m_for_budget, stored_bytes


def update_cost_ns(make, m, elems, ws, reps=5):
    """Median per-element update cost on a stream long relative to the sketch.

    Measured separately from the accuracy trials on purpose. With a short
    stream the cost is dominated by filling the registers for the first
    time, which scales with m and says nothing about steady-state
    throughput: at the 4 KB budget the same code costs 1039 ns/element at
    n=1e4 but 58 ns at n=1e6. Early stopping only pays off once the sketch
    is full, so the reported figure uses the long stream. Sketch
    construction stays outside the timer.
    """
    n_elems = len(elems)
    per_rep = []
    for r in range(reps):
        sk = make(m, 10_000 + r)
        t0 = time.perf_counter()
        sk.add_many(elems, ws)
        per_rep.append((time.perf_counter() - t0) / n_elems * 1e9)
    return statistics.median(per_rep)


def measure_estimate_latency(sketch, estimate_attr, reps=7, target=0.25):
    """Median query latency from long groups of back-to-back calls.

    A single Python-level timer interval is too short for the direct
    estimators and folds several microseconds of timer/binding overhead into
    their reported cost.  Repeated calls retain the real Python API boundary
    but amortize the timer itself.
    """
    method = getattr(sketch, estimate_attr)
    method()  # warmup
    t0 = time.perf_counter()
    for _ in range(3):
        method()
    per_call = (time.perf_counter() - t0) / 3
    calls = max(3, int(target / max(per_call, 1e-9)))

    # A three-call pilot is noisy for sub-microsecond estimators. Calibrate the
    # group size with progressively longer runs so the recorded groups really
    # reach the requested duration.
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(calls):
            method()
        elapsed = time.perf_counter() - t0
        if elapsed >= 0.9 * target:
            break
        calls = max(calls + 1, math.ceil(calls * target / max(elapsed, 1e-9)))

    groups = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(calls):
            method()
        groups.append((time.perf_counter() - t0) / calls * 1e6)
    return statistics.median(groups), groups, calls


def run_method(
    make, est_attr, m, elems, ws, lam, trials, *, measure_latency=False
):
    """RSE/bias and query latency, plus a failure count for out-of-window scales.

    Accuracy uses independently built sketches. Query latency, requested only
    for the table's in-window scale, uses repeated calls on the first sketch;
    update cost is measured by `update_cost_ns` on its own stream.
    """
    errs, broken = [], 0
    timing_sketch = None
    for s in range(trials):
        sk = make(m, s)
        sk.add_many(elems, ws)
        if timing_sketch is None:
            timing_sketch = sk
        est = getattr(sk, est_attr)()
        if not math.isfinite(est) or est <= 0.0:
            broken += 1
            continue
        errs.append(est / lam - 1.0)
    if measure_latency:
        est_us, est_groups, est_calls = measure_estimate_latency(
            timing_sketch, est_attr
        )
    else:
        est_us, est_groups, est_calls = float("nan"), [], 0
    cost = {
        "est_us": est_us,
        "est_groups_us": est_groups,
        "est_calls_per_group": est_calls,
    }
    if not errs:
        return {"m": m, "status": "fail", "broken": broken, "errors": [],
                "rse": float("nan"), "bias": float("nan"), **cost}
    e = np.asarray(errs)
    rse = math.sqrt(float(np.mean(e**2)))
    # "fail" also covers estimates that stay finite but are meaningless:
    # out of window, QSketch's registers saturate and its estimate
    # collapses towards zero, i.e. a relative error of -100%.
    status = "ok" if (broken == 0 and rse < 0.5) else "fail"
    return {"m": m, "status": status, "broken": broken, "errors": e,
            "rse": rse, "bias": float(e.mean()), **cost}


def bytes_for_target(make, c: float, target: float):
    """Footprint needed for RSE <= target, from the measured constant c."""
    m_need = int(math.ceil((c / target) ** 2 + 2))
    return stored_bytes(make(m_need, 0)), m_need


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--trials", type=int, default=150)
    ap.add_argument("--scale-trials", type=int, default=40,
                    help="trials for the out-of-window scales; a format "
                         "either represents the scale or it does not, so "
                         "detecting failure needs far fewer repetitions "
                         "than measuring an RSE")
    ap.add_argument("--target-rse", type=float, default=TARGET_RSE)
    ap.add_argument("--scale-n", type=int, default=10_000,
                    help="stream length for the out-of-window checks; these "
                         "ask whether a format represents the scale at all, "
                         "which needs neither a long stream nor many trials")
    ap.add_argument("--lambda", dest="lam", type=float, default=1.0e12,
                    help="total stream weight of the table itself; any value "
                         "well inside the 77-decade float32/QSketch window "
                         "gives the same accuracy")
    args = ap.parse_args()
    scales_local = (args.lam,) + OUT_OF_WINDOW

    # One stream carries accuracy, update cost and query latency. Holding a
    # long stream per scale would cost hundreds of MB and dominate the run,
    # so the out-of-window checks get their own short streams.
    streams = {scales_local[0]: stat.weighted_stream(
        n=args.n, total_weight=scales_local[0], dist="uniform", seed=0)}
    for lam in scales_local[1:]:
        streams[lam] = stat.weighted_stream(
            n=args.scale_n, total_weight=lam, dist="uniform", seed=0)

    print(f"budget {args.budget} B, n={args.n}, Lambda={args.lam:g}, "
          f"{args.trials} trials (out-of-window checks: n={args.scale_n})")
    hdr = (f"{'method':10s} {'b':>3} {'m':>6} " +
           " ".join(f"{'L=%.0e' % s:>14}" for s in scales_local) +
           f" {'upd ns':>8} {'est us':>8} "
           f"{'KB@%.0f%%' % (100*args.target_rse):>9}")
    print(hdr)
    print("-" * len(hdr))

    raw, rows = {}, []
    for label, b, grid_ratio, est_attr, make in methods():
        m = max_m_for_budget(make, args.budget)
        k = None if grid_ratio is None else grid_ratio(m)
        tfac = 1.0 if k is None else grid_penalty(k)
        per_scale, cells = {}, []
        for lam in scales_local:
            elems, ws = streams[lam]
            tr = args.trials if lam == scales_local[0] else args.scale_trials
            r = run_method(
                make,
                est_attr,
                m,
                elems,
                ws,
                lam,
                tr,
                measure_latency=(lam == scales_local[0]),
            )
            per_scale[f"{lam:g}"] = r
            cells.append("fail" if r["status"] == "fail"
                         else f"{100*r['rse']:.2f}%")
        base = per_scale[f"{scales_local[0]:g}"]
        upd_ns = update_cost_ns(make, m, *streams[scales_local[0]])
        c = base["rse"] * math.sqrt(m - 2)
        tgt_bytes, m_need = bytes_for_target(make, c, args.target_rse)
        print(f"{label:10s} {b:>3} {m:>6} " +
              " ".join(f"{c_:>14}" for c_ in cells) +
              f" {upd_ns:>8.0f} {base['est_us']:>8.1f} "
              f"{tgt_bytes/1024:>9.1f}")
        rows.append({"label": label, "b": b, "m": m, "k": k,
                     "rse": base["rse"], "bias": base["bias"],
                     "pred": tfac / math.sqrt(m - 2),
                     "est_us": base["est_us"], "upd_ns": upd_ns,
                     "target_kb": tgt_bytes / 1024, "target_m": m_need,
                     "scales": {k: v["status"] for k, v in per_scale.items()}})
        raw[f"{label} b={b}"] = {
            "m": m, "target_bytes": tgt_bytes, "target_m": m_need,
            "upd_ns": upd_ns, "est_us": base["est_us"],
            "est_groups_us": base["est_groups_us"],
            "est_calls_per_group": base["est_calls_per_group"],
            "scales": {k: {"status": v["status"], "rse": v["rse"],
                           "bias": v["bias"], "broken": v["broken"],
                           "errors": (v["errors"].tolist()
                                      if len(v["errors"]) else [])}
                       for k, v in per_scale.items()}}

    worst = max(abs(r["bias"]) for r in rows)
    print(f"\nworst |RBias| at Lambda={scales_local[0]:g}: {100*worst:.2f}%")
    f64_kb = rows[0]["target_kb"]
    print(f"memory to reach {100*args.target_rse:.0f}% RSE, "
          f"relative to FES [f64]:")
    for r in rows:
        print(f"  {r['label']:10s} b={r['b']:<3} {r['target_kb']:6.1f} KB "
              f"({f64_kb / r['target_kb']:.1f}x less)")

    print("\nLaTeX rows (Sketch & b & m & RSE (pred) & RBias & upd ns & est us):")
    for r in rows:
        print(f"{r['label']} & {r['b']} & {r['m']} & "
              f"{100*r['rse']:.1f} ({100*r['pred']:.1f}) & "
              f"{100*r['bias']:+.2f} & {r['upd_ns']:.0f} & "
              f"{r['est_us']:.1f} \\\\")
    print("\nscale status per method (in-window / 1e50 / 1e200):")
    for r in rows:
        print(f"  {r['label']:10s} b={r['b']:<3} " +
              " ".join(f"{s:>4}" for s in r["scales"].values()))

    path = save_result(
        "budget-table",
        {"budget": args.budget, "n": args.n, "trials": args.trials,
         "scales": [f"{s:g}" for s in scales_local],
         "target_rse": args.target_rse},
        raw,
    )
    print(f"\nraw results -> {path}")


if __name__ == "__main__":
    main()
