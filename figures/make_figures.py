#!/usr/bin/env python3
"""Regenerate the paper's main-body figures with unified LogExpSketch labels.

Outputs column-width PDFs (3.35 x ~2.1 in) sized for the ACM two-column
format, with the Okabe-Ito colorblind-safe palette and a FIXED color->entity
mapping shared by all figures. Identity is never color-alone: every series
also has a unique marker and line style.

Usage:
  python figures/make_figures.py [--out figures/out] [--only fisher,...]
Figures: fisher, shifted, memory, throughput
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from weighted_cardinality_estimation import (
    ExpSketch,
    FastExpSketch,
    FastExpSketchFloat32,
    LogExpSketch,
    QSketch,
    stat,
)

# ── style ────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.size": 7.5,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 6.3,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "lines.linewidth": 1.3,
    "lines.markersize": 3.2,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.85",
    "pdf.fonttype": 42,
})

COL_W = 3.35  # ACM \columnwidth in inches

# Okabe-Ito palette; color follows the ENTITY across all figures.
C = {
    "qsketch":  "#D55E00",  # vermillion — the KDD'24 baseline
    "les_full": "#0072B2",  # blue       — LogExpSketch(b, v_max), the hero
    "les_shift": "#009E73", # green      — LogExpSketch(k, shift)
    "les_k2":   "#E69F00",  # orange     — LogExpSketch(k=2) = QSketch regs
    "f64":      "#555555",  # gray       — FastExpSketch float64
    "f32":      "#56B4E9",  # sky        — FastExpSketch float32
    "theory":   "#000000",
}
# sequential blues for ordered b-sweeps (magnitude job)
BLUES = ["#9ecae1", "#6baed6", "#3182bd", "#08519c"]

STYLE = {  # marker, linestyle per entity (identity never color-alone)
    "qsketch":  dict(marker="s", ls="-"),
    "les_full": dict(marker="o", ls="-"),
    "les_shift": dict(marker="^", ls="-"),
    "les_k2":   dict(marker="D", ls="-"),
    "f64":      dict(marker="v", ls=":"),
    "f32":      dict(marker="<", ls="-."),
}


def save(fig, out: str, name: str) -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}/{name}.pdf")
    fig.savefig(f"{out}/{name}.png", dpi=200)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Fig. 1: Fisher information loss ratio ────────────────────────────────────

def fisher_ratio(k: float, lam: float, b: int = 8) -> float:
    rmin = -(1 << (b - 1)) + 1
    rmax = (1 << (b - 1)) - 1
    r = np.arange(rmin + 1, rmax, dtype=float)
    c0 = np.power(k, -r)          # k^{-r}
    c1 = c0 / k                   # k^{-(r+1)}
    A = lam * c1
    B = lam * c0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        denom = -np.expm1(-(B - A))          # e^{-A} - e^{-B} = e^{-A} * denom
        term = (c1 - c0) ** 2 * np.exp(-B) / denom
    term = np.nan_to_num(term, nan=0.0, posinf=0.0)
    x = lam * k ** (-float(rmax))
    boundary = (k ** (-2.0 * rmax) * math.exp(-x) / (-math.expm1(-x))
                if x > 1e-300 else 0.0)
    info = float(np.sum(term)) + boundary
    if info <= 0:
        return float("nan")  # window saturated: no information at this (k, lam)
    return (1.0 / lam**2) / info


def fig_fisher(out: str) -> None:
    log("fig fisher: numeric evaluation")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(COL_W, 1.45), constrained_layout=True)

    lams = np.logspace(0, 12, 25)
    for kk, col in zip([1.3, 1.7, 2.0, 2.4], BLUES):
        rho = [fisher_ratio(kk, la) for la in lams]
        ax1.plot(np.log10(lams), rho, color=col, marker="o", ms=2.2,
                 label=f"$k={kk}$")
    ax1.set_xlabel(r"$\log_{10}\Lambda$")
    ax1.set_ylabel(r"$\rho(k,\Lambda)$")
    ax1.set_ylim(1.0, 1.23)
    ax1.legend(ncols=2, columnspacing=0.8, handlelength=1.4)
    ax1.set_title(r"(a) Stream scale", loc="left", pad=5)

    ks = np.linspace(1.05, 3.0, 60)
    # Lambda=100 keeps even k=1.05 inside the b=8 window; rho is Lambda-free
    rho_k = [fisher_ratio(kk, 100.0) for kk in ks]
    ax2.plot(ks, rho_k, color=C["les_full"], lw=1.5, label=r"$\rho(k)$")
    ax2.plot(ks, 1 + np.log(ks) ** 2 / 6, color=C["theory"], ls="--", lw=0.9,
             label=r"$1 + \ln^2\! k/6$")
    ax2.plot([2.0], [fisher_ratio(2.0, 100.0)], marker="o", ms=4,
             color=C["qsketch"], zorder=5)
    ax2.annotate(r"$\rho(2)\!\approx\!1.075$", xy=(2.0, fisher_ratio(2.0, 100.0)),
                 xytext=(2.02, 1.02), fontsize=6.5)
    ax2.set_xlabel(r"grid ratio $k$")
    ax2.legend(handlelength=1.4)
    ax2.set_title(r"(b) Grid spacing", loc="left", pad=5)

    save(fig, out, "fisher-info-loss-ratio")
    plt.close(fig)


# ── helpers for empirical RSE ────────────────────────────────────────────────

def rse_single_weight(make, lam: float, trials: int, est: str = "estimate") -> float:
    """RSE over trials; each trial inserts ONE element of weight lam.

    Registers depend on the stream only through its total weight (min-stability),
    so a single heavy element is statistically equivalent and much faster.
    """
    errs = []
    for s in range(trials):
        sk = make(s)
        sk.add("x", lam)
        errs.append(getattr(sk, est)() / lam - 1.0)
    return stat.compute_rse(errs)


# ── Fig. 3: shifted vs unshifted across scales ───────────────────────────────

def fig_shifted(out: str, trials: int = 400, m: int = 200) -> None:
    log("fig shifted: RSE vs scale")
    # +-48 decades: far beyond any fixed window shown, so the flat shifted
    # curves read as scale-free rather than merely wide.
    logs = np.arange(-48, 49, 3)
    # A 2x2 family scheme (validated CVD-safe, worst pair dE 18.3): hue encodes
    # the family (warm = fixed window, i.e. QSketch-style registers; green =
    # shifted), lightness encodes the width (light = 4 bits, dark = 6), and the
    # line style repeats the family (broken = fixed window, solid = shifted).
    series = [
        # s0b4 is mostly off-scale (two near-vertical spikes): dense dots,
        # a heavier stroke, and a higher zorder keep it visible.
        (r"$b{=}4$", "#E69F00",
         dict(marker="v", ls=(0, (1, 0.8)), lw=1.8, ms=4.2, zorder=5),
         lambda s: LogExpSketch(m, s, k=2.0, b=4)),
        (r"$b{=}6$", "#D55E00", dict(marker="s", ls="-.", lw=1.4, ms=3.4),
         lambda s: LogExpSketch(m, s, k=2.0, b=6)),
        (r"shift, $b{=}4$", "#45B08C",
         dict(marker="D", ls="-", lw=1.4, ms=3.0, markevery=2),
         lambda s: LogExpSketch(m, s, k=2.0, b=4, shift=True)),
        (r"shift, $b{=}6$", "#00795A",
         dict(marker="^", ls="-", lw=1.7, ms=3.8, zorder=4, markevery=2),
         lambda s: LogExpSketch(m, s, k=2.0, b=6, shift=True)),
    ]
    fig, ax = plt.subplots(figsize=(COL_W, 1.55), constrained_layout=True)
    for label, col, sty, make in series:
        rses = [rse_single_weight(make, 10.0**e, trials, "estimate_direct")
                for e in logs]
        # White marker rims keep identity where curves share the baseline.
        ax.plot(logs, [100 * r for r in rses], color=col, label=label,
                markeredgecolor="white", markeredgewidth=0.5, **sty)
    theo = 100.0 / math.sqrt(m - 2)
    # The x-range is wider than the tested scales so the reference line has
    # visible stubs on both sides of the data.
    ax.axhline(theo, color=C["theory"], ls=":", lw=0.9,
               label="ExpSketch")
    ax.set_xlim(-58, 58)
    ax.set_xlabel(r"$\log_{10}\Lambda$")
    ax.set_ylabel("RSE [%]")
    ax.set_ylim(0, 40)
    # One-row legend above the axes: it must never cover the curves.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5,
              fontsize=6.1, columnspacing=1.4, handlelength=1.3,
              handletextpad=0.4, frameon=False)
    save(fig, out, "kqsketch-shifted-rse-vs-lam")
    plt.close(fig)


# ── Fig. 7: accuracy per byte ────────────────────────────────────────────────

# Same labels, grids and estimators as the main-text table
# (benchmark/budget_table.py), so the figure and the table can be read
# together. LES uses the k-guideline, which is what Section 6 states.
FAMS = [
    ("FES [f64]", "f64", "estimate",
     lambda m, s: FastExpSketch(m, seed=s)),
    ("FES [f32]", "f32", "estimate",
     lambda m, s: FastExpSketchFloat32(m, seed=s)),
    # The 15-bit custom float is not a configuration of the paper; it
    # stays as an extra baseline in benchmark/compare_memory_budget.py.
    ("QS $b{=}8$", "qsketch", "estimate",
     lambda m, s: QSketch(m, seed=s, amount_bits=8)),
    ("LES $b{=}6$", "les_shift", "estimate_direct",
     lambda m, s: LogExpSketch(m, s, b=6, delta=1e-8)),
    ("LES $b{=}10$", "les_full", "estimate_direct",
     lambda m, s: LogExpSketch(m, s, b=10, delta=1e-8)),
]


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmark"))
from budget_accounting import max_m_for_budget, stored_bytes  # noqa: E402


def fig_memory(out: str, trials: int = 600, n: int = 5000) -> None:
    log("fig memory: accuracy per byte sweep")
    lam = 5.5 * n
    els, ws = stat.weighted_stream(n=n, total_weight=lam, dist="uniform", seed=0)
    budgets = [512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
    fig, ax = plt.subplots(figsize=(COL_W, 2.02), constrained_layout=True)
    for label, ent, est, make in FAMS:
        xs, ys = [], []
        for budget in budgets:
            m = max_m_for_budget(make, budget)
            if m < 8:
                continue
            errs = []
            for s in range(trials):
                sk = make(m, s)
                sk.add_many(els, ws)
                errs.append(getattr(sk, est)() / lam - 1.0)
            xs.append(stored_bytes(make(m, 0)))
            ys.append(100 * stat.compute_rse(errs))
        se = 1.0 / math.sqrt(2 * trials)          # relative SE of an RSE estimate
        lo = [y * (1 - 2 * se) for y in ys]
        hi = [y * (1 + 2 * se) for y in ys]
        ax.fill_between(xs, lo, hi, color=C[ent], alpha=0.15, linewidth=0)
        ax.plot(xs, ys, color=C[ent], label=label, **STYLE[ent])
        log(f"  {label}: done")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("stored sketch size [KB]")
    ax.set_ylabel("RSE [%]")
    ax.set_xticks([512, 1024, 2048, 4096, 8192],
                  ["0.5", "1", "2", "4", "8"])
    # Decade pattern 1-2-5 on the log axis: any denser set (2,3,4,5,7,10)
    # puts the gridlines at visibly uneven distances and reads as an error.
    ax.set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    ax.minorticks_off()
    ax.legend(loc="upper right", ncols=1, handlelength=1.5,
              fontsize=6.0, labelspacing=0.25, borderaxespad=0.25)
    save(fig, out, "memory-to-accuracy-sweep")
    plt.close(fig)


# ── Fig. 8: update throughput ────────────────────────────────────────────────

def fig_throughput(out: str, n_per_m: int = 100) -> None:
    # Per-element cost at a FIXED n/m ratio: a constant n would conflate the
    # cost model with the warm-up share (n/m = 625 at m=32 but 5 at m=4096).
    log(f"fig throughput: update time vs m (n = {n_per_m}*m)")
    ms = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    series = [
        ("ExpSketch (naive)", "f64", dict(marker="v", ls=":"),
         lambda m, s: ExpSketch(m, seed=s)),
        ("FES [f64]", "f64", dict(marker="D", ls="--"),
         lambda m, s: FastExpSketch(m, seed=s)),
        ("FES [f32]", "f32", STYLE["f32"],
         lambda m, s: FastExpSketchFloat32(m, seed=s)),
        ("QS $b{=}8$", "qsketch", STYLE["qsketch"],
         lambda m, s: QSketch(m, seed=s, amount_bits=8)),
        ("LES $b{=}6$", "les_shift", STYLE["les_shift"],
         lambda m, s: LogExpSketch(m, s, b=6, delta=1e-8)),
        ("LES $b{=}10$", "les_full", STYLE["les_full"],
         lambda m, s: LogExpSketch(m, s, b=10, delta=1e-8)),
    ]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(COL_W, 1.48), constrained_layout=True)
    streams = {m: stat.weighted_stream(n=n_per_m * m, total_weight=5.5 * n_per_m * m,
                                       dist="uniform", seed=0) for m in ms}
    results = {}
    for label, ent, sty, make in series:
        ys = []
        for m in ms:
            els, ws = streams[m]
            n = len(els)
            nreps = 3 if label.startswith("ExpSketch") and m >= 1024 else 5
            reps = []
            for rep in range(nreps):
                sk = make(m, rep)
                t0 = time.perf_counter()
                sk.add_many(els, ws)
                reps.append((time.perf_counter() - t0) / n * 1e6)  # us/el
            ys.append(statistics.median(reps))
        results[label] = (ent, sty, ys)
        rates = ", ".join(f"m={m}: {1.0 / y:.1f}" for m, y in zip(ms, ys))
        log(f"  {label} [M elems/s] {rates}")

    # ── (a) absolute cost: the scaling story (naive O(m) vs sublinear) ──
    ent, sty, ys = results["ExpSketch (naive)"]
    ax1.plot(ms, ys, color="#888888", **sty)
    ax1.annotate("naive", xy=(ms[-3], ys[-3]), xytext=(-1, 6),
                 textcoords="offset points", ha="right",
                 fontsize=6.3, color="#555555")
    ent, sty, ys = results["FES [f64]"]
    ax1.plot(ms, ys, color=C["f64"], **sty)
    ax1.annotate("fast", xy=(ms[-3], ys[-3]), xytext=(2, -9),
                 textcoords="offset points", fontsize=6.3, color="#333333")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel(r"sketch size $m$")
    ax1.set_ylabel(r"update time [$\mu$s/el.]")
    ax1.set_xticks([32, 512, 4096], ["32", "512", "4096"])
    ax1.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax1.minorticks_off()

    # ── (b) overhead vs fast float64: separates the 10-40% bundle ──
    base = results["FES [f64]"][2]
    ax2.axhline(1.0, color=C["f64"], lw=0.9, ls=":")
    ax2.annotate("f64 = 1", xy=(ms[0], 1.0), xytext=(1, -8),
                 textcoords="offset points", fontsize=6.0, color=C["f64"])
    # f32 is not drawn: register width does not affect update speed,
    # so its curve just shadows the f64 = 1 line.
    for label in ["QS $b{=}8$", "LES $b{=}6$", "LES $b{=}10$"]:
        ent, sty, ys = results[label]
        ax2.plot(ms, [y / b for y, b in zip(ys, base)],
                 color=C[ent], label=label, **sty)
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel(r"sketch size $m$")
    ax2.set_ylabel("overhead vs f64")
    ax2.set_xticks([32, 512, 4096], ["32", "512", "4096"])
    ax2.set_ylim(0.55, 2.0)
    ax2.minorticks_off()
    ax2.legend(loc="upper right", fontsize=5.6, handlelength=1.3,
               labelspacing=0.2, borderaxespad=0.2)
    save(fig, out, "wce-update-time-vs-m-pareto")
    plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────────────

ALL = {
    "fisher": fig_fisher,
    "shifted": fig_shifted,
    "memory": fig_memory,
    "throughput": fig_throughput,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="figures/out")
    ap.add_argument("--only", default=None,
                    help="comma-separated subset of: " + ",".join(ALL))
    args = ap.parse_args()
    todo = args.only.split(",") if args.only else list(ALL)
    for name in todo:
        ALL[name](args.out)
    log("all done")


if __name__ == "__main__":
    main()
