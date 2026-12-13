#!/usr/bin/env python3
"""Set operations on pairs of REAL weighted streams (paper Section 6.3).

Stream pairs, built from the Section 6.4 datasets with the SAME element
weights as the cardinality experiment (a weight is a global property of
the element, as the WCE model and the sketch algebra require):

  LIBSVM corpora (real-sim, rcv1, news20; binary class labels):
    element  = feature (word) id, weight = its total TF-IDF mass in the
               full corpus;
    stream A = features appearing in label>0 documents,
    stream B = features appearing in label<0 documents.
    The overlap is the vocabulary shared by the two document classes,
    weighted by corpus mass.

  Libimseti (rater, profile, rating):
    element  = rated profile, weight = total ratings it received;
    stream A = profiles rated by even-id raters,
    stream B = profiles rated by odd-id raters (two random panels).

For each pair we estimate, from independently built common-seed sketches:
union (from the merged sketch), weighted Jaccard
(J = max{0, 1 - alpha^ - beta^} from the win-statistic inversion),
intersection (J_hat * union_hat), difference (alpha^ * union_hat, the
paper's win route), and report RSE against the exact ground truth, next
to the predictions of the two-set accuracy lemma. Prints a LaTeX table
body and stores raw per-trial errors in
results/set-operations-real.json.

Usage:
  python benchmark/real_set_operations.py [--m 1024] [--trials 200]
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
    FastExpSketch,
    FastExpSketchFloat32,
    LogExpSketch,
    stat,
)

from les_grid import guideline_v_max
from results_io import save_result


def float_difference(skA, skB, est_union: float) -> float:
    """Continuous-route difference for float-register sketches: the
    fraction of positions where A's register is strictly smaller (A wins)
    times the union estimate (ExpSketch's CoU estimator)."""
    ra = np.asarray(skA.get_registers())
    rb = np.asarray(skB.get_registers())
    return float(np.mean(ra < rb)) * est_union

DATA = Path(__file__).resolve().parent.parent / "data"


# ── stream-pair loading (cached) ─────────────────────────────────────────────

def load_libsvm_pair(name: str) -> tuple[dict[str, float], set[str], set[str]]:
    """Global feature weights + the feature sets of the two classes."""
    cache = DATA / f"{name}.pair.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    weights: dict[str, float] = {}
    pos: set[str] = set()
    neg: set[str] = set()
    with bz2.open(DATA / f"{name}.bz2", "rt") as f:
        for line in f:
            toks = line.split()
            side = pos if float(toks[0]) > 0 else neg
            for tok in toks[1:]:
                idx, val = tok.split(":")
                weights[idx] = weights.get(idx, 0.0) + abs(float(val))
                side.add(idx)
    cache.write_bytes(pickle.dumps((weights, pos, neg)))
    return weights, pos, neg


def load_libimseti_pair() -> tuple[dict[str, float], set[str], set[str]]:
    cache = DATA / "libimseti.pair.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    weights: dict[str, float] = {}
    even: set[str] = set()
    odd: set[str] = set()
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
            rater, target, rating = parts[0], parts[1], float(parts[2])
            weights[target] = weights.get(target, 0.0) + rating
            (even if int(rater) % 2 == 0 else odd).add(target)
    cache.write_bytes(pickle.dumps((weights, even, odd)))
    return weights, even, odd


PAIRS = [
    ("Real-sim", lambda: load_libsvm_pair("real-sim")),
    ("RCV1", lambda: load_libsvm_pair("rcv1_train.binary")),
    ("News20", lambda: load_libsvm_pair("news20.binary")),
    ("Libimseti", load_libimseti_pair),
]


# ── experiment ───────────────────────────────────────────────────────────────

def run_pair(weights: dict[str, float], A: set[str], B: set[str],
             make, trials: int) -> dict:
    WI = sum(weights[x] for x in A & B)
    WU = sum(weights[x] for x in A | B)
    WD_ab = sum(weights[x] for x in A - B)
    WD_ba = sum(weights[x] for x in B - A)
    # Report the larger of the two set differences (on highly similar
    # pairs the smaller side carries almost no mass); the direction is
    # recorded in the output.
    a_side = WD_ab >= WD_ba
    WD = WD_ab if a_side else WD_ba
    true = {"union": WU, "inter": WI, "diff": WD, "jacc": WI / WU}

    ae = list(A)
    aw = [weights[x] for x in ae]
    be = list(B)
    bw = [weights[x] for x in be]

    errs = {k: [] for k in true}
    for s in range(trials):
        skA = make(s); skA.add_many(ae, aw)
        skB = make(s); skB.add_many(be, bw)
        skU = make(s); skU.add_many(ae, aw)
        skU.merge(skB)
        est_union = skU.estimate()
        if hasattr(skA, "jaccard_corrected"):
            j_hat = skA.jaccard_corrected(skB)
            est_diff = (skA.estimate_difference(skB) if a_side
                        else skB.estimate_difference(skA))
        else:
            j_hat = skA.jaccard_struct(skB)
            est_diff = (float_difference(skA, skB, est_union) if a_side
                        else float_difference(skB, skA, est_union))
        est_inter = j_hat * est_union
        for k, est in [("union", est_union), ("inter", est_inter),
                       ("diff", est_diff), ("jacc", j_hat)]:
            errs[k].append(est / true[k] - 1.0)
    out = {k: stat.compute_rse(v) for k, v in errs.items()}
    out["true"] = true
    out["errors"] = errs
    out["diff_direction"] = "A\\B" if a_side else "B\\A"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=int, default=1024)
    ap.add_argument("--b", type=int, default=8)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--widths", type=int, nargs="+", default=None,
                    help="register-width sweep instead of a single b")
    args = ap.parse_args()
    m = args.m
    vmax = guideline_v_max(m)
    widths = args.widths or [args.b]

    configs = [
        (f"LES(b={b},vmax)",
         lambda s, b=b: LogExpSketch(m, s, b=b, v_max=vmax))
        for b in widths
    ] + [
        ("f32", lambda s: FastExpSketchFloat32(m, seed=s)),
        ("f64", lambda s: FastExpSketch(m, seed=s)),
    ]

    print(f"m={m}, b={widths}, trials={args.trials}, v_max={vmax:g}")
    raw = {}
    latex = []
    rse = {}
    for name, loader in PAIRS:
        weights, A, B = loader()
        WI = sum(weights[x] for x in A & B)
        WU = sum(weights[x] for x in A | B)
        WD_ab = sum(weights[x] for x in A - B)
        WD_ba = sum(weights[x] for x in B - A)
        d_dir = "A\\B" if WD_ab >= WD_ba else "B\\A"
        jw, alpha = WI / WU, max(WD_ab, WD_ba) / WU
        pred = {
            "union": 1 / math.sqrt(m - 2),
            "inter": 1 / math.sqrt(jw * m),
            "diff": 1 / math.sqrt(alpha * m),
            "jacc": math.sqrt((1 - jw) / (m * jw)),
        }
        print(f"\n{name}: |A|={len(A)}, |B|={len(B)}, |A&B|={len(A & B)}, "
              f"J_w={jw:.3f}, diff={d_dir} share={alpha:.3f}, union={WU:.3g}")
        print(f"  lemma prediction: union {100*pred['union']:5.2f}%  "
              f"inter {100*pred['inter']:5.2f}%  diff {100*pred['diff']:6.2f}%  "
              f"Jw {100*pred['jacc']:5.2f}%")
        raw[name] = {"J_w": jw, "alpha": alpha, "diff_direction": d_dir,
                     "predictions": pred}
        for cname, make in configs:
            r = run_pair(weights, A, B, make, args.trials)
            print(f"  {cname:<16} union {100*r['union']:5.2f}%  "
                  f"inter {100*r['inter']:5.2f}%  diff {100*r['diff']:6.2f}%  "
                  f"Jw {100*r['jacc']:5.2f}%")
            raw[name][cname] = r["errors"]
            rse[(name, cname)] = {k: r[k] for k in
                                  ("union", "inter", "diff", "jacc")}
            if cname.startswith("LES") and not args.widths:
                latex.append(
                    f"{name} & {jw:.2f} & {100*r['union']:.1f} & "
                    f"{100*r['inter']:.1f} & "
                    f"{100*r['diff']:.1f} ({100*pred['diff']:.1f}) & "
                    f"{100*r['jacc']:.2f} ({100*pred['jacc']:.2f}) \\\\")

    if args.widths:
        names = [n for n, _ in PAIRS]
        print("\nLaTeX rows (b, then RSE relative to FES [f64], "
              "worst of the four datasets):")
        for b in widths:
            cells = [f"${b}$"]
            for key in ("diff", "jacc"):
                ratios = [rse[(n, f"LES(b={b},vmax)")][key]
                          / rse[(n, "f64")][key] for n in names]
                cells.append(f"{max(ratios):.2f}")
                print(f"  b={b:2d} {key:5s} " +
                      " ".join(f"{n}={r:.2f}" for n, r in zip(names, ratios)))
            print(" & ".join(cells) + " \\\\")
    else:
        print("\nLaTeX rows (LES; measured, prediction in parentheses):")
        for row in latex:
            print(row)

    path = save_result(
        f"set-operations-real{'-widths' if args.widths else ''}",
        {"m": m, "b": widths, "trials": args.trials, "v_max": vmax},
        raw,
    )
    print(f"raw results -> {path}")


if __name__ == "__main__":
    main()
