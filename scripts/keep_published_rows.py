"""Keep the published results of the original study's methods in results/.

The six models of the original study and every reference method (raw signal, |FFT|,
MiniRocket, the 1D-CNN, the polarity probe, residual energy) were run for the paper on an
x86 CPU. Their result tables are in paper_results/ at commit 795c77b, and a rerun on x86
reproduces them exactly. On another CPU architecture a rerun differs slightly: TiRex's
recurrence, the 1D-CNN's training and single decision flips move
a few values by up to 0.05. So that adding models cannot change a published number, this
script replaces, in every result table that paper_results/ holds, the rows of the methods
present at that commit with the published rows. Rows of methods added since (TimesFM 2.5,
Sundial, Moirai 2) are kept as computed here.

How far this machine's rows were from the published ones is recorded in
results/published_rows.csv: per file and method, the rows compared and the largest absolute
difference of any value column.

    python scripts/keep_published_rows.py              # after the four task scripts
    python scripts/keep_published_rows.py --check      # report only, change nothing
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gwtsfm.config import RESULTS  # noqa: E402
from compare_results import git_file, git_files  # noqa: E402

PUBLISHED = "795c77b"          # last commit of the six-model study
IGNORE = {"seconds"}


def merge(ref: pd.DataFrame, new: pd.DataFrame, name: str) -> tuple[pd.DataFrame, list[dict]]:
    """Published rows for the published methods, new rows for the others; plus the drift."""
    values = [c for c in ref.columns if c not in IGNORE and ref[c].dtype.kind == "f"]
    keys = [c for c in ref.columns if c not in IGNORE and c not in values]
    published = set(ref.method)
    report = []
    for m in sorted(published):
        a, b = ref[ref.method == m].copy(), new[new.method == m].copy()
        for df in (a, b):
            df["_k"] = df.groupby(keys, dropna=False).cumcount()
        # match published and recomputed rows of method m on their key columns
        j = a.merge(b, on=keys + ["_k"], suffixes=("_ref", "_new"))
        diff = 0.0
        for c in values:
            x, y = j[f"{c}_ref"].to_numpy(float), j[f"{c}_new"].to_numpy(float)
            d = np.where((x == y) | (np.isnan(x) & np.isnan(y)), 0.0, np.abs(x - y))
            diff = max(diff, float(np.nan_to_num(d, nan=np.inf).max()) if len(d) else 0.0)
        report.append(dict(file=name, method=m, rows_published=len(a), rows_here=len(b), rows_matched=len(j),
                           max_abs_diff=diff))
    added = new[~new.method.isin(published)]
    return pd.concat([ref, added[ref.columns]], ignore_index=True), report


def main():
    """Merge the published rows back into results/ (or, with --check, only report the drift)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", default=PUBLISHED)
    ap.add_argument("--check", action="store_true", help="only report the differences")
    args = ap.parse_args()
    rows = []
    for path in git_files(args.rev, "paper_results"):
        rel = Path(path).relative_to("paper_results")
        if len(rel.parts) < 2:            # audits.json is written into paper_results/ directly
            continue
        target = RESULTS / rel
        ref_bytes = git_file(args.rev, path)
        if rel.suffix == ".json":
            same = target.exists() and json.loads(ref_bytes) == json.loads(target.read_text())
            rows.append(dict(file=str(rel), method="(all)", max_abs_diff=0.0 if same else np.nan))
            if not same and not args.check:
                target.write_bytes(ref_bytes)
            continue
        merged, report = merge(pd.read_csv(io.BytesIO(ref_bytes)), pd.read_csv(target), str(rel))
        rows += report
        added = sorted(set(merged.method) - set(r["method"] for r in report))
        print(f"{rel}: published rows kept for {len(report)} methods; added methods: {added}")
        if not args.check:
            merged.to_csv(target, index=False)
    R = pd.DataFrame(rows)
    if not args.check:
        R.to_csv(RESULTS / "published_rows.csv", index=False)
    drift = R[R.max_abs_diff > 0]
    print("largest difference between this machine and the published rows:")
    print(drift.sort_values("max_abs_diff", ascending=False).head(20).to_string(index=False)
          if len(drift) else "  none")


if __name__ == "__main__":
    main()
