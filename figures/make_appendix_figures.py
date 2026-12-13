#!/usr/bin/env python3
"""Regenerate the paper's Figures 2 and 4-6 in the main-figure style.

Covers the shifted-window register histograms (Fig. 2), the QSketch
PMF overlays (Fig. 4), the 600-decade scale sweep (Fig. 5), and the
asymptotic-prediction check of the direct estimator (Fig. 6).

Usage:
  python figures/make_appendix_figures.py [--out figures/out] [--only a,b]
Figures: scale_sweep, qsketch_hist, shift_hist, delta_check
"""

from __future__ import annotations

import argparse
import math
import statistics

import numpy as np
import matplotlib.pyplot as plt

from make_figures import (  # style is applied on import
    C, COL_W, log, rse_single_weight, save,
)
from weighted_cardinality_estimation import (
    FastExpSketch,
    FastExpSketchFloat32,
    LogExpSketch,
    QSketch,
)

VERMS = ["#fdae6b", "#f16913", "#d94801", "#7f2704"]  # sequential oranges


# ── Fig. 5: robustness across 600 decades ────────────────────────────────────

def fig_scale_sweep(out: str, m: int = 50, trials: int = 500) -> None:
    log("scale sweep: 600 decades")
    logs = np.arange(-300, 301, 20)
    series = [
        ("FastExpSketch[f64]", C["f64"], dict(marker="v", ls=":"),
         lambda s: FastExpSketch(m, seed=s)),
        ("FastExpSketch[f32]", C["f32"], dict(marker="<", ls="-."),
         lambda s: FastExpSketchFloat32(m, seed=s)),
    ] + [
        (f"QSketch $b={b}$", col, dict(marker="s", ls="--"),
         (lambda b: lambda s: QSketch(m, seed=s, amount_bits=b))(b))
        for b, col in zip([6, 8, 10, 12], VERMS)
    ]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2), constrained_layout=True)
    for label, col, sty, make in series:
        ys = []
        for e in logs:
            lam = 10.0 ** float(e)
            errs = []
            for s in range(trials):
                sk = make(s)
                sk.add("x", lam)
                est = sk.estimate()
                err = abs(est / lam - 1.0) if math.isfinite(est) else 1.0
                errs.append(min(err, 1.0))
            ys.append(statistics.fmean(errs))
        ax.plot(logs, ys, color=col, label=label, ms=2.2, **sty)
        log(f"  {label}: done")
    for x in (-307.6, 308.2):
        ax.axvline(x, color="0.4", lw=0.8)
    ax.set_xlabel(r"$\log_{10}\Lambda$")
    ax.set_ylabel("mean relative error")
    ax.set_ylim(0, 1.05)
    ax.legend(ncols=2, columnspacing=0.7, handlelength=1.4, fontsize=5.8)
    save(fig, out, "app-scale-sweep")
    plt.close(fig)


# ── Figs. 2 and 4: register histograms with PMF overlays ────────────────────

def psi_pmf(r: np.ndarray, k: float, lam: float, rmin: int, rmax: int):
    """Truncated floor-grid register PMF (Definition 3.1)."""
    p = np.exp(-lam * k ** (-(r + 1.0))) - np.exp(-lam * k ** (-r * 1.0))
    p = np.where(r == rmin, np.exp(-lam * k ** (-(rmin + 1.0))), p)
    p = np.where(r == rmax, 1.0 - np.exp(-lam * k ** (-float(rmax))), p)
    return p


def fig_qsketch_hist(out: str, m: int = 500, sketches: int = 500) -> None:
    log("qsketch register histogram")
    lam = 1e6
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.95),
                             constrained_layout=True)
    for ax, b in zip(axes, [7, 5]):
        rmin, rmax = -(1 << (b - 1)) + 1, (1 << (b - 1)) - 1
        counts = np.zeros(rmax - rmin + 1)
        for s in range(sketches):
            sk = QSketch(m, seed=s, amount_bits=b)
            sk.add("x", lam)
            for r in sk.get_registers():
                counts[r - rmin] += 1
        xs = np.arange(rmin, rmax + 1)
        ax.bar(xs, counts / counts.sum(), width=1.0, color=C["qsketch"],
               alpha=0.65, label="empirical")
        pmf = psi_pmf(xs.astype(float), 2.0, lam, rmin, rmax)
        ax.plot(xs, pmf, color="k", lw=1.0, label=r"$\Psi$ PMF")
        ax.axvline(rmin, color="0.4", lw=0.8, ls="--")
        ax.axvline(rmax, color="0.4", lw=0.8, ls=":")
        ax.set_title(f"$b={b}$", loc="left")
        ax.set_xlabel("register value")
    axes[0].set_ylabel("fraction of registers")
    axes[0].legend(handlelength=1.2)
    save(fig, out, "app-qsketch-hist")
    plt.close(fig)


def fig_shift_hist(out: str, m: int = 500, sketches: int = 500) -> None:
    log("shifted register histogram")
    lam, b, k = 1e6, 5, 1.5
    cap = (1 << b) - 1
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.55),
                             constrained_layout=True)
    for ax, (shift, col, title) in zip(axes, [
        (False, C["qsketch"], r"(a) unshifted"),
        (True, C["les_shift"], r"(b) shifted"),
    ]):
        counts = np.zeros(cap + 1)
        offset = 0
        for s in range(sketches):
            sk = LogExpSketch(m, s, k=k, b=b, shift=shift)
            sk.add("x", lam)
            for r in sk.get_registers():
                counts[r] += 1
            offset = sk.get_offset()
        ax.bar(np.arange(cap + 1), counts / counts.sum(), width=1.0,
               color=col, alpha=0.8)
        ax.axvline(0, color="k", lw=0.9, ls="--")
        ax.axvline(cap, color="k", lw=0.9, ls=":")
        ax.set_title(title, loc="left", fontsize=7)
        ax.set_xlabel("position in window")
        if shift:
            ax.annotate(f"offset $= {offset}$", xy=(0.45, 0.9),
                        xycoords="axes fraction", fontsize=6.5)
    axes[0].set_ylabel("fraction of registers")
    save(fig, out, "app-shift-hist")
    plt.close(fig)


# ── Fig. 6: asymptotic-prediction check of the direct estimator ─────────────

def c_floor(k: float) -> float:
    return (k + 1) * math.log(k) / (k - 1) - 1.0


def fig_delta_check(out: str, trials: int = 4000) -> None:
    log("delta-method check")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL_W, 1.95),
                                   constrained_layout=True)
    ms = [50, 100, 200, 400, 800, 1600]
    th = [100 * math.sqrt(c_floor(2.0) / m) for m in ms]
    ax1.plot(ms, th, color="k", ls="--", lw=0.9,
             label=r"$\sqrt{c(k)/m}$")
    ys = [100 * rse_single_weight(
        (lambda m=m: lambda s: LogExpSketch(m, s, k=2.0, b=9))(),
        1000.0, trials, "estimate_direct") for m in ms]
    ax1.plot(ms, ys, color=C["qsketch"], marker="o", ms=2.6, ls="none",
             label="measured")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel("$m$"); ax1.set_ylabel("RSE [%]")
    ax1.set_title("(a) $k=2$", loc="left", fontsize=7)
    ax1.legend(handlelength=1.3, fontsize=6)

    ks = np.linspace(1.1, 2.4, 12)
    m = 1000
    ax2.plot(ks, [math.sqrt(c_floor(k)) for k in ks], color="k", ls="--",
             lw=0.9, label=r"$\sqrt{c(k)}$")
    ys = []
    for k in ks:
        r = rse_single_weight(
            (lambda k=k: lambda s: LogExpSketch(m, s, k=float(k), b=9))(),
            1000.0, trials, "estimate_direct")
        ys.append(r * math.sqrt(m))
    ax2.plot(ks, ys, color=C["qsketch"], marker="o", ms=2.6, ls="none",
             label="measured")
    log("  k-sweep: done")
    ax2.set_xlabel("$k$"); ax2.set_ylabel(r"RSE$\cdot\sqrt{m}$")
    ax2.set_title("(b) $m=1000$", loc="left", fontsize=7)
    save(fig, out, "app-delta-check")
    plt.close(fig)


ALL = {
    "scale_sweep": fig_scale_sweep,
    "qsketch_hist": fig_qsketch_hist,
    "shift_hist": fig_shift_hist,
    "delta_check": fig_delta_check,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="figures/out")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    todo = args.only.split(",") if args.only else list(ALL)
    for name in todo:
        ALL[name](args.out)
    log("all appendix figures done")


if __name__ == "__main__":
    main()
