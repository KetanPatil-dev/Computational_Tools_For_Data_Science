"""Benchmark of A-Priori against PCY, Multistage and Multihash on the same baskets.

Every (method, support) setting runs in a fresh Python process, so that its peak memory
is measured on its own and not hidden by an earlier, larger run. Inside that process the
baskets are loaded and numba's compiled functions are warmed up on a toy example first;
the reported peak is the growth of the process's peak resident memory after that point,
i.e. what the mining itself needs on top of the baskets.

Run one setting from the project folder:
    python -m src.benchmark apriori 1e-4
    python -m src.benchmark pcy 1e-4 22        (2^22 buckets)
It prints one JSON line. `run(...)` calls this for many settings and returns a DataFrame.
"""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METHODS = ("apriori", "pcy", "multistage", "multihash")


def _peak_rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3  # bytes on macOS, KiB on Linux


def _toy():
    from .data import Baskets
    lists = [[1, 2, 3], [1, 2, 5], [1, 3, 4], [2, 4], [1, 2, 3, 4]]
    indptr = np.cumsum([0] + [len(b) for b in lists]).astype(np.int64)
    return Baskets(indptr, np.concatenate(lists).astype(np.int32), np.arange(len(lists), dtype=np.int32))


def measure(method, support, log_buckets=22):
    """One setting, in the current process. Returns a dict of measurements."""
    from .apriori import apriori_pairs
    from .data import load_baskets
    from .pcy import frequent_pairs

    baskets = load_baskets()
    toy = _toy()
    apriori_pairs(toy, 2)
    frequent_pairs(toy, 2, "multistage", n_buckets=16)  # compiles/loads every numba function used below
    base = _peak_rss_mb()

    min_count = int(support * len(baskets))
    t0 = time.perf_counter()
    if method == "apriori":
        timings = {}
        pairs, item_counts = apriori_pairs(baskets, min_count, timings)
        n = int((item_counts >= min_count).sum())
        row = {"pass seconds": [timings["pass 1 s"], timings["pass 2 s"]],
               "frequent items": n, "candidate pairs": n * (n - 1) // 2,
               "buckets": None, "frequent buckets": None}
    else:
        pairs, stats = frequent_pairs(baskets, min_count, method, n_buckets=1 << log_buckets)
        row = {"pass seconds": stats["pass seconds"], "frequent items": stats["frequent items"],
               "candidate pairs": stats["candidate pairs"], "buckets": f"2^{log_buckets}",
               "frequent buckets": stats["frequent buckets"]}
    seconds = time.perf_counter() - t0
    return {"method": method, "support": support, "min count": min_count, **row,
            "frequent pairs": len(pairs), "seconds": seconds,
            "peak MB": max(_peak_rss_mb() - base, 0.0),
            "pair checksum": int((pairs["item_a"].astype(np.int64) * 7 + pairs["item_b"] * 13
                                  + pairs["count"] * 17).sum())}


def run(settings, log_buckets=22):
    """Run every (method, support) pair in its own process; returns one row per setting."""
    rows = []
    for method, support in settings:
        out = subprocess.run([sys.executable, "-m", "src.benchmark", method, repr(support), str(log_buckets)],
                             cwd=ROOT, capture_output=True, text=True)
        if out.returncode != 0:
            last = (out.stderr.strip().splitlines() or ["unknown error"])[-1]
            rows.append({"method": method, "support": support, "error": last})
            continue
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    method, support = sys.argv[1], float(sys.argv[2])
    log_b = int(sys.argv[3]) if len(sys.argv) > 3 else 22
    if method not in METHODS:
        raise SystemExit(f"method must be one of {METHODS}")
    print(json.dumps(measure(method, support, log_b)))
