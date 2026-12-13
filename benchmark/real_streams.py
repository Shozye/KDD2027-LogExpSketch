#!/usr/bin/env python3
"""Weighted cardinality on real streams (QSketch's datasets).

Datasets (see data/): LIBSVM real-sim, rcv1_train.binary, news20.binary
(elements = word/feature ids, weight = total TF-IDF mass of the feature) and
KONECT Libimseti (elements = rated profiles, weight = sum of received
ratings). Each dataset yields one WCE instance (n distinct weighted
elements, ground truth Lambda = sum of weights).

For every sketch configuration we pick the largest m whose TOTAL footprint
fits --budget bytes, run --trials seeds, and report the RSE. Prints a LaTeX
table body for the paper.
"""

from __future__ import annotations

import argparse
import bz2
import math
import pickle
import tarfile
import time
from pathlib import Path

from results_io import save_result

from weighted_cardinality_estimation import (
    FastExpSketchFloat32,
    LogExpSketch,
    MemoryFlag,
    QSketch,
    stat,
)

DATA = Path(__file__).resolve().parent.parent / "data"
DELTA = 1.0e-8


# ── dataset loading (aggregated per distinct element, cached) ────────────────

def load_libsvm(name: str) -> tuple[list[str], list[float]]:
    cache = DATA / f"{name}.cache.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    agg: dict[str, float] = {}
    with bz2.open(DATA / f"{name}.bz2", "rt") as f:
        for line in f:
            for tok in line.split()[1:]:
                idx, val = tok.split(":")
                agg[idx] = agg.get(idx, 0.0) + abs(float(val))
    elems = list(agg.keys())
    weights = [agg[e] for e in elems]
    cache.write_bytes(pickle.dumps((elems, weights)))
    return elems, weights


def load_libimseti() -> tuple[list[str], list[float]]:
    cache = DATA / "libimseti.cache.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    agg: dict[str, float] = {}
    with tarfile.open(DATA / "libimseti.tar.bz2", "r:bz2") as tar:
        member = next(m for m in tar.getmembers() if "/out." in m.name)
        f = tar.extractfile(member)
        assert f is not None
        for raw in f:
            line = raw.decode()
            if line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            target, rating = parts[1], float(parts[2])
            agg[target] = agg.get(target, 0.0) + rating
    elems = list(agg.keys())
    weights = [agg[e] for e in elems]
    cache.write_bytes(pickle.dumps((elems, weights)))
    return elems, weights


DATASETS = [
    ("Real-sim", lambda: load_libsvm("real-sim")),
    ("RCV1", lambda: load_libsvm("rcv1_train.binary")),
    ("News20", lambda: load_libsvm("news20.binary")),
    ("Libimseti", load_libimseti),
]


# ── configurations ───────────────────────────────────────────────────────────

def configs():
    """The main-text table's configurations, re-measured on real streams.

    Same grids and same estimators as budget_table.py, so the two tables
    can be read as one experiment on two kinds of data.
    """
    return [
        ("QS $b{=}8$", "estimate",
         lambda m, s: QSketch(m, seed=s, amount_bits=8)),
        ("LES $b{=}6$", "estimate_direct",
         lambda m, s: LogExpSketch(m, s, b=6, delta=DELTA)),
        ("LES $b{=}10$", "estimate_direct",
         lambda m, s: LogExpSketch(m, s, b=10, delta=DELTA)),
        ("FES [f32]", "estimate",
         lambda m, s: FastExpSketchFloat32(m, seed=s)),
    ]


from budget_accounting import max_m_for_budget  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--trials", type=int, default=200)
    args = ap.parse_args()

    results = []
    for dname, loader in DATASETS:
        t0 = time.time()
        elems, weights = loader()
        lam = sum(weights)
        n = len(elems)
        print(f"[{dname}] n={n:,} Lambda={lam:.3g} "
              f"(loaded in {time.time()-t0:.1f}s)", flush=True)
        row = {"name": dname, "n": n, "lam": lam, "rse": {}, "errors": {}}
        for cname, est, make in configs():
            m = max_m_for_budget(make, args.budget)
            errs = []
            t0 = time.time()
            for s in range(args.trials):
                sk = make(m, s)
                sk.add_many(elems, weights)
                errs.append(getattr(sk, est)() / lam - 1.0)
            rse = stat.compute_rse(errs)
            row["rse"][cname] = (rse, m)
            row["errors"][cname] = errs
            print(f"  {cname:<38} m={m:>5} RSE={100*rse:5.2f}% "
                  f"({time.time()-t0:.0f}s)", flush=True)
        results.append(row)

    print(f"\ntheory hint: RSE ~ 1/sqrt(m-2); budget={args.budget}B, "
          f"trials={args.trials}")
    print("\nLaTeX rows (dataset & n & Lambda & QSketch & LES-shift & "
          "LES-b10 & f32):")
    for row in results:
        cells = " & ".join(f"{100*row['rse'][c][0]:.1f}"
                           for c, _, _ in configs())
        print(f"{row['name']} & {row['n']:,} & "
              f"{row['lam']:.2g} & {cells} \\\\")

    path = save_result(
        "real-streams",
        {"budget": args.budget, "trials": args.trials,
         "configs": [c for c, _, _ in configs()]},
        {row["name"]: {"n": row["n"], "lambda": row["lam"],
                       "m": {c: row["rse"][c][1] for c in row["rse"]},
                       "errors": row["errors"]}
         for row in results},
    )
    print(f"raw results -> {path}")


if __name__ == "__main__":
    main()
