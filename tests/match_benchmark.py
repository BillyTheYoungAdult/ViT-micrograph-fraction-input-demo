"""Test 1 of the spec: does the demo reproduce the benchmark?

Runs every example through fracseg with the benchmark's own settings (SAM encoder + classical, pixels, random forest
with scikit-learn defaults = 100 trees and unlimited depth, no smoothing, true fractions with a 1 pp band) and
compares rmIoU for plain, G1, G2 and G3 with the benchmark's results (P4_sam, regime A, pixel level, error 0).
Pass = every difference within 0.01.

    .venv/bin/python tests/match_benchmark.py [--only REGEX] [--csv path/to/P4_sam__A.csv]
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

from fracseg import examples as ex, pipeline, runner      # noqa: E402
from fracseg.settings import Settings                     # noqa: E402

BENCH_CSV = Path.home() / "Projects/ViT_Pipeline/output_v1/experiments/2026-12-12_fraction_benchmark/results/P4_sam__A.csv"
NAMES = {"plain": "plain", "G1": "G1_prior_shift", "G2": "G2_sinkhorn", "G3": "G3_graphcut_pull"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--csv", default=str(BENCH_CSV))
    ap.add_argument("--out", default="tests/match_benchmark_result.csv")
    a = ap.parse_args()
    b = pd.read_csv(a.csv)
    b = b[(b.level == "pixel") & ((b.guidance == "plain") | (b.error_pp == 0))]
    ref = b.set_index(["uid", "guidance"]).rmiou.to_dict()
    s = Settings(model="sam", rf_trees=100, rf_depth=0, compare="all", use_true_fractions=True)
    rows = []
    for uid in ex.catalogue():
        if a.only and not re.search(a.only, uid):
            continue
        t0 = time.perf_counter()
        it = runner.example_item(uid)
        r = pipeline.run([it], s, lambda items, m: runner.get_deep(items, m, s.upsampling))
        rec = r["per_image"][0]
        row = dict(uid=uid, seconds=round(time.perf_counter() - t0, 1))
        for k, name in NAMES.items():
            mine = rec["scores"][k]["rmiou"]
            theirs = ref.get((uid, name), np.nan)
            row[f"{k}_demo"], row[f"{k}_bench"], row[f"{k}_diff"] = round(mine, 4), theirs, round(mine - theirs, 4)
        rows.append(row)
        print(row, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    diffs = d[[c for c in d if c.endswith("_diff")]].abs()
    print("\nmax |diff| per method:\n", diffs.max().round(4).to_string())
    print("PASS" if (diffs.max() <= 0.01).all() else "FAIL: some differences exceed 0.01")


if __name__ == "__main__":
    main()
