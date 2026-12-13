#!/usr/bin/env python3
"""Multiway queries over p > 3 real sets: p consecutive stream slices.

The paper's three real expressions (real_multiway_formulas.py) cut each
stream into p consecutive equal slices. Growing p keeps that rule, so
here too each stream is cut into p CONSECUTIVE equal slices and the two
queries are the natural ones for a stream:

  every  = S_1 n ... n S_p   the persistent vocabulary, present in every
                             slice of the stream
  unique = exactly one S_i   the transient vocabulary, present in one
                             slice and never again

Both are verified irreducible to a two-set operation for every p >= 3.
They also sit at opposite ends of the subset lattice, so together they
bracket the reconstruction cost: rho~ of a singleton region is one
corrected two-set difference, while rho~ of the full intersection is what
remains after subtracting all 2^p - 2 other regions.

Unlike the synthetic sweep (multiway_scaling.py), rho_F here moves with p
on its own -- longer streams cut into more slices have a smaller
persistent core -- so this run answers "does it work on real data" while
the synthetic one isolates the effect of p at a FIXED share.

One parse per corpus serves every p: the membership of an element in the
slices of all requested p values is packed into a single integer.

Usage:
  python benchmark/real_multiway_scaling.py [--m 1024] [--trials 200]
  python benchmark/real_multiway_scaling.py --probe    # shares only
"""

from __future__ import annotations

import argparse
import bz2
import math
import pickle
import tarfile
from pathlib import Path

import numpy as np

from weighted_cardinality_estimation import (
    FastExpSketchFloat32,
    LogExpSketch,
)

from multiway import estimate_expression
from query_reducibility import is_binary_reducible
from les_grid import guideline_v_max
from results_io import save_result

DATA = Path(__file__).resolve().parent.parent / "data"

P_VALUES = (2, 3, 4, 5, 6, 7, 8)
OFFSET = {}
_off = 0
for _p in P_VALUES:
    OFFSET[_p] = _off
    _off += _p


def _packed(frac: float) -> int:
    """Slice membership of one position, for every p at once."""
    bits = 0
    for p in P_VALUES:
        i = min(p - 1, int(frac * p))
        bits |= 1 << (OFFSET[p] + i)
    return bits


# ── loading (one parse per corpus, cached) ───────────────────────────────────

def load_libsvm(name: str):
    cache = DATA / f"{name}.pslice.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    with bz2.open(DATA / f"{name}.bz2", "rt") as f:
        ndoc = sum(1 for _ in f)
    weights: dict[str, float] = {}
    packed: dict[str, int] = {}
    with bz2.open(DATA / f"{name}.bz2", "rt") as f:
        for doc, line in enumerate(f):
            bits = _packed(doc / ndoc)
            for tok in line.split()[1:]:
                idx, val = tok.split(":")
                weights[idx] = weights.get(idx, 0.0) + abs(float(val))
                packed[idx] = packed.get(idx, 0) | bits
    cache.write_bytes(pickle.dumps((weights, packed)))
    return weights, packed


def load_libimseti():
    cache = DATA / "libimseti.pslice.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    weights: dict[str, float] = {}
    ratings: list[tuple[int, str]] = []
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
            rater, target, rating = int(parts[0]), parts[1], float(parts[2])
            weights[target] = weights.get(target, 0.0) + rating
            ratings.append((rater, target))
    raters = sorted({r for r, _ in ratings})
    pos = {r: i / len(raters) for i, r in enumerate(raters)}
    packed: dict[str, int] = {}
    for r, tgt in ratings:
        packed[tgt] = packed.get(tgt, 0) | _packed(pos[r])
    cache.write_bytes(pickle.dumps((weights, packed)))
    return weights, packed


DATASETS = [
    ("Real-sim", lambda: load_libsvm("real-sim")),
    ("RCV1", lambda: load_libsvm("rcv1_train.binary")),
    ("News20", lambda: load_libsvm("news20.binary")),
    ("Libimseti", load_libimseti),
]


# ── experiment ───────────────────────────────────────────────────────────────

def membership(packed: dict[str, int], p: int) -> dict[str, int]:
    """Element -> p-bit slice-membership mask."""
    shift, mask = OFFSET[p], (1 << p) - 1
    return {x: (bits >> shift) & mask for x, bits in packed.items()}


def masks_of(family: str, p: int) -> set[int]:
    if family == "every":
        return {(1 << p) - 1}
    return {1 << i for i in range(p)}


def f32_expression(sketches, m: int, masks: set[int]) -> float:
    """The continuous ExpSketch scheme on float32 registers."""
    R = np.stack([np.asarray(s.get_registers()) for s in sketches])
    vmin = R.min(axis=0)
    lab = np.zeros(m, dtype=np.int64)
    for i in range(R.shape[0]):
        lab |= (R[i] == vmin).astype(np.int64) << i
    share = float(np.isin(lab, list(masks)).mean())
    return share * (m - 1) / float(vmin.sum())


def run_case(weights, memb, p, family, m, b, trials):
    masks = masks_of(family, p)
    total = 0.0
    truth = 0.0
    sets: list[list[str]] = [[] for _ in range(p)]
    ws: list[list[float]] = [[] for _ in range(p)]
    for x, mk in memb.items():
        w = weights[x]
        total += w
        if mk in masks:
            truth += w
        for i in range(p):
            if mk >> i & 1:
                sets[i].append(x)
                ws[i].append(w)
    rho = truth / total
    if truth <= 0.0:
        return {"rho_F": 0.0, "rse": float("nan"), "rse_f32": float("nan"),
                "pred": float("nan"), "ratio": float("nan"),
                "bias": float("nan"), "errors": np.zeros(0)}

    vmax = guideline_v_max(m)
    e_les, e_f32 = [], []
    for s in range(trials):
        les = [LogExpSketch(m, s, b=b, v_max=vmax) for _ in range(p)]
        f32 = [FastExpSketchFloat32(m, seed=s) for _ in range(p)]
        for i in range(p):
            les[i].add_many(sets[i], ws[i])
            f32[i].add_many(sets[i], ws[i])
        e_les.append(estimate_expression(les, lambda A: A in masks) / truth - 1.0)
        e_f32.append(f32_expression(f32, m, masks) / truth - 1.0)
    e = np.asarray(e_les)
    rse = math.sqrt(float(np.mean(e**2)))
    pred = 1.0 / math.sqrt(rho * m)
    return {"rho_F": rho, "rse": rse,
            "rse_f32": math.sqrt(float(np.mean(np.asarray(e_f32) ** 2))),
            "pred": pred, "ratio": rse / pred, "bias": float(e.mean()),
            "errors": e}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=int, default=1024)
    ap.add_argument("--b", type=int, default=8)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--p", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()

    for p in args.p:
        if p not in OFFSET:
            raise SystemExit(f"p={p} not in P_VALUES {P_VALUES}")
        for family in ("every", "unique"):
            if p >= 3 and is_binary_reducible(masks_of(family, p), p):
                raise SystemExit(f"{family} at p={p} is binary-reducible")

    chosen = [(n, l) for n, l in DATASETS
              if args.datasets is None or n in args.datasets]
    raw, rows = {}, []
    for name, loader in chosen:
        weights, packed = loader()
        raw[name] = {}
        for p in args.p:
            memb = membership(packed, p)
            for family in ("every", "unique"):
                if args.probe:
                    masks = masks_of(family, p)
                    tot = sum(weights.values())
                    hit = sum(weights[x] for x, mk in memb.items() if mk in masks)
                    print(f"{name:10s} p={p} {family:6s} rho_F={hit/tot:.4f}")
                    continue
                r = run_case(weights, memb, p, family, args.m, args.b,
                             args.trials)
                r.update(dataset=name, p=p, family=family)
                rows.append(r)
                raw[name][f"p={p}/{family}"] = {
                    k: r[k] for k in ("rho_F", "pred", "errors")}
                print(f"{name:10s} p={p} {family:6s} rho_F={r['rho_F']:.4f}  "
                      f"RSE={100*r['rse']:6.2f}%  pred={100*r['pred']:6.2f}%  "
                      f"ratio={r['ratio']:4.2f}x  f32={100*r['rse_f32']:6.2f}%  "
                      f"bias={100*r['bias']:+6.2f}%")
    if args.probe:
        return

    print("\nLaTeX rows (dataset, then per p: rho_F and RSE (pred)):")
    for name, _ in chosen:
        for family in ("every", "unique"):
            cells = [f"{name} {family}"]
            for r in rows:
                if r["dataset"] == name and r["family"] == family:
                    cells.append(f"{r['rho_F']:.3f}")
                    cells.append(f"{100*r['rse']:.1f} ({100*r['pred']:.1f})")
            print(" & ".join(cells) + " \\\\")

    path = save_result(
        "multiway-real-scaling",
        {"m": args.m, "b": args.b, "trials": args.trials, "p": args.p,
         "slices": "p consecutive equal slices of the stream"},
        raw,
    )
    print(f"\nraw results -> {path}")


if __name__ == "__main__":
    main()
