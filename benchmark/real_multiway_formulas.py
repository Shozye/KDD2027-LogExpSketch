#!/usr/bin/env python3
"""Three irreducible set expressions of growing arity, on real streams.

Each stream is cut into p consecutive equal slices, and the query is a
set expression over those slices. One decomposition rule serves every p,
so the three expressions differ only in what they ask for:

  p=3  turnover   ((S1 n S2) \\ S3) u (S3 \\ (S1 u S2))
                  elements established in the first two slices and gone
                  in the last, plus the ones that appear only in the last
  p=6  transient  exactly one S_i
                  elements present in a single slice and never again
  p=9  core       S1 n ... n S9
                  elements present in every slice

They also sit at different places in the subset lattice, which is what
the reconstruction of Section 5.2 pays for: a singleton region is one
corrected two-set difference, the full intersection is what remains
after subtracting all 2^p - 2 other shares, and turnover mixes the two.
All three are verified irreducible to a two-set operation on merged
sketches (query_reducibility.py), so none of them is a repackaged
two-set query.

Datasets follow the pair experiment: LIBSVM corpora are sliced by
document order, with S_i the features of slice i weighted by their
TF-IDF mass in the whole corpus; Libimseti is sliced by rater-id
percentile, with S_i the profiles rated by those raters, weighted by
total ratings received.

Reported per case: rho_F, the RSE of the paper's multiway algorithm, the
prediction 1/sqrt(rho_F m), and the RSE of FES [f64] running the
continuous ExpSketch scheme on the same slices as an unquantized reference.

Raw per-trial errors go to results/multiway-real-formulas.json
(register-width sweeps to results/multiway-real-formulas-widths.json).

Usage:
  python benchmark/real_multiway_formulas.py [--m 1024] [--b 8] [--trials 200]
  python benchmark/real_multiway_formulas.py --probe
  python benchmark/real_multiway_formulas.py --widths 6 8 10 12 --datasets RCV1
"""

from __future__ import annotations

import argparse
import bz2
import math
import pickle
import tarfile
from pathlib import Path

import numpy as np

from weighted_cardinality_estimation import FastExpSketch, LogExpSketch

from multiway import estimate_expression
from query_reducibility import is_binary_reducible
from les_grid import guideline_v_max
from results_io import save_result

DATA = Path(__file__).resolve().parent.parent / "data"

# (label, p); the masks are built by masks_of below.
FORMULAS = (("turnover", 3), ("transient", 6), ("core", 9))
P_VALUES = tuple(p for _, p in FORMULAS)

OFFSET = {}
_off = 0
for _p in P_VALUES:
    OFFSET[_p] = _off
    _off += _p


def masks_of(label: str, p: int) -> set[int]:
    if label == "turnover":
        return {0b011, 0b100}
    if label == "transient":
        return {1 << i for i in range(p)}
    if label == "core":
        return {(1 << p) - 1}
    raise ValueError(label)


def _packed(frac: float) -> int:
    """Slice membership of one stream position, for every p at once."""
    bits = 0
    for p in P_VALUES:
        i = min(p - 1, int(frac * p))
        bits |= 1 << (OFFSET[p] + i)
    return bits


# ── loading (one parse per corpus, cached) ───────────────────────────────────

CACHE_TAG = "slice369"


def load_libsvm(name: str):
    cache = DATA / f"{name}.{CACHE_TAG}.pkl"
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
    cache = DATA / f"libimseti.{CACHE_TAG}.pkl"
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

def slices_of(weights, packed, label, p):
    """Element lists and weights per slice, plus rho_F and the truth."""
    masks = masks_of(label, p)
    shift, keep = OFFSET[p], (1 << p) - 1
    elems: list[list[str]] = [[] for _ in range(p)]
    ws: list[list[float]] = [[] for _ in range(p)]
    total = truth = 0.0
    for x, bits in packed.items():
        mk = (bits >> shift) & keep
        w = weights[x]
        total += w
        if mk in masks:
            truth += w
        for i in range(p):
            if mk >> i & 1:
                elems[i].append(x)
                ws[i].append(w)
    return elems, ws, truth / total, truth


def float_expression(sketches, m: int, masks: set[int]) -> float:
    """The continuous ExpSketch scheme: argmin-set frequency times the union."""
    R = np.stack([np.asarray(s.get_registers()) for s in sketches])
    vmin = R.min(axis=0)
    lab = np.zeros(m, dtype=np.int64)
    for i in range(R.shape[0]):
        lab |= (R[i] == vmin).astype(np.int64) << i
    share = float(np.isin(lab, list(masks)).mean())
    return share * (m - 1) / float(vmin.sum())


def run_case(elems, ws, truth, rho, label, p, m, b, trials):
    masks = masks_of(label, p)
    vmax = guideline_v_max(m)
    e_les, e_f64 = [], []
    for s in range(trials):
        les = [LogExpSketch(m, s, b=b, v_max=vmax) for _ in range(p)]
        f64 = [FastExpSketch(m, seed=s) for _ in range(p)]
        for i in range(p):
            les[i].add_many(elems[i], ws[i])
            f64[i].add_many(elems[i], ws[i])
        e_les.append(estimate_expression(les, lambda A: A in masks) / truth - 1)
        e_f64.append(float_expression(f64, m, masks) / truth - 1)
    e = np.asarray(e_les)
    rse = math.sqrt(float(np.mean(e**2)))
    pred = 1.0 / math.sqrt(rho * m)
    rse_f64 = math.sqrt(float(np.mean(np.asarray(e_f64) ** 2)))
    return {"rho_F": rho, "rse": rse, "rse_f64": rse_f64, "pred": pred,
            "ratio": rse / pred, "vs_f64": rse / rse_f64,
            "bias": float(e.mean()), "errors": e, "errors_f64": e_f64}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=int, default=1024)
    ap.add_argument("--b", type=int, default=8)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--widths", type=int, nargs="+", default=None,
                    help="register-width sweep instead of a single b")
    ap.add_argument("--probe", action="store_true",
                    help="report rho_F only, without running sketches")
    ap.add_argument("--tag", default="",
                    help="suffix for the results file, e.g. --tag=-m4096")
    args = ap.parse_args()

    for label, p in FORMULAS:
        if is_binary_reducible(masks_of(label, p), p):
            raise SystemExit(f"{label} at p={p} is binary-reducible")

    chosen = [(n, l) for n, l in DATASETS
              if args.datasets is None or n in args.datasets]
    widths = args.widths or [args.b]
    raw, rows = {}, []
    for name, loader in chosen:
        weights, packed = loader()
        raw[name] = {}
        for label, p in FORMULAS:
            elems, ws, rho, truth = slices_of(weights, packed, label, p)
            if args.probe:
                print(f"{name:10s} {label:10s} p={p}  rho_F={rho:.4f}")
                continue
            for b in widths:
                r = run_case(elems, ws, truth, rho, label, p,
                             args.m, b, args.trials)
                r.update(dataset=name, formula=label, p=p, b=b)
                rows.append(r)
                raw[name][f"{label}/b={b}"] = {
                    k: r[k] for k in ("rho_F", "pred", "errors", "errors_f64")}
                print(f"{name:10s} {label:10s} p={p} b={b:2d}  "
                      f"rho_F={rho:.4f}  RSE={100*r['rse']:6.2f}%  "
                      f"pred={100*r['pred']:6.2f}%  ratio={r['ratio']:4.2f}x  "
                      f"f64={100*r['rse_f64']:6.2f}%  "
                      f"vs_f64={r['vs_f64']:4.2f}x  "
                      f"bias={100*r['bias']:+6.2f}%")
    if args.probe:
        return

    if args.widths:
        print("\nLaTeX rows (b, then RSE relative to FES [f64] per formula):")
        for b in widths:
            cells = [f"${b}$"]
            for label, _ in FORMULAS:
                sel = [r for r in rows if r["b"] == b and r["formula"] == label]
                cells.append(" ".join(f"{r['vs_f64']:.2f}" for r in sel))
            print(" & ".join(cells) + " \\\\")
    else:
        print("\nLaTeX rows (dataset, then per formula: rho_F and RSE (pred)):")
        for name, _ in chosen:
            cells = [name]
            for label, _ in FORMULAS:
                r = next(r for r in rows
                         if r["dataset"] == name and r["formula"] == label)
                cells.append(f"${r['rho_F']:.3f}$")
                cells.append(f"{100*r['rse']:.1f} ({100*r['pred']:.1f})")
            print(" & ".join(cells) + " \\\\")

    tag = args.tag or ("-widths" if args.widths else "")
    path = save_result(
        f"multiway-real-formulas{tag}",
        {"m": args.m, "b": widths, "trials": args.trials,
         "formulas": {label: p for label, p in FORMULAS},
         "slices": "p consecutive equal slices of the stream"},
        raw,
    )
    print(f"\nraw results -> {path}")


if __name__ == "__main__":
    main()
