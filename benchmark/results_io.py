"""Raw-result storage for benchmarks.

Every experiment saves its raw output (per-point or per-trial arrays plus
all parameters) as JSON under results/, so figures and tables can be
restyled or recomputed without rerunning the experiment.

Convention:
    results/<name>.json         – latest local run (scratch, not versioned)
    paper_results/<name>.json   – the runs reported in the paper (versioned,
                                  never written by the scripts)

The payload is {"name", "created", "params", "data"}; numpy scalars and
arrays are converted automatically.
"""

from __future__ import annotations

import json
import os
import time

RESULTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "results")
)


def _jsonable(obj):
    import numpy as np

    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON-serializable: {type(obj)}")


def save_result(name: str, params: dict, data: dict, results_dir: str | None = None) -> str:
    """Write results/<name>.json and return its path."""
    out = results_dir or RESULTS_DIR
    os.makedirs(out, exist_ok=True)
    payload = {
        "name": name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "params": params,
        "data": data,
    }
    path = os.path.join(out, f"{name}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, default=_jsonable)
    return path


def load_result(name: str, results_dir: str | None = None) -> dict:
    path = os.path.join(results_dir or RESULTS_DIR, f"{name}.json")
    with open(path) as f:
        return json.load(f)
