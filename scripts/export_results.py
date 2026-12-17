"""Copy the reference result tables from results/ into paper_results/ (kept in git).

Also writes paper_results/embedding_timing.csv: one row per embedding file set, from the
timing.jsonl logs under data/embeddings*/ (model, data, device, seconds, signals).

    python scripts/export_results.py
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gwtsfm.config import DATA, RESULTS, ROOT  # noqa: E402

FILES = {
    "task1_gwtcw": ["cv_metrics.csv", "fewshot.csv", "data_summary.json"],
    "task2_nasa": ["signal_auc.csv", "measurement_auc.csv", "growth_curve.csv"],
    "task3_ogw1": ["metrics.csv", "network_localisation.csv", "spearman.csv"],
    "task3_temperature": ["identity.json", "summary.csv", "per_position.csv", "by_gap.csv"],
    "models": ["models.csv"],
    "ext_mps": ["numerics.csv", "downstream_task2.csv"],
    "ext_temperature": ["summary.csv", "by_gap.csv", "locality.csv", "timing.csv"],
    "ext_pooling": ["summary.csv"],
    "ext_nasa": ["summary.csv", "condition_similarity.csv"],
    "ext_stats": ["task1_ci.csv", "task1_pairs.csv", "task1_repeated_cv.csv", "task1_fewshot20.csv",
                  "task2_per_specimen.csv", "task2_pairs.csv", "task3_ci.csv", "task3_pairs.csv"],
    "ext_task3": ["regression.csv", "leave_zone_out.csv", "dropout.csv"],
}


def timing_table() -> pd.DataFrame:
    """One row per timing.jsonl line under data/embeddings*/: model, data, device, seconds."""
    rows = []
    for f in sorted(DATA.glob("embeddings*/**/timing.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append(dict(data=str(f.parent.relative_to(DATA)), model=r["model"], device=r.get("device"),
                                 seconds=r.get("seconds"), signals=r.get("n"), dim=r.get("dim")))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    # copy the listed result files; a missing file is reported, not an error
    for task, names in FILES.items():
        dst = ROOT / "paper_results" / task
        dst.mkdir(parents=True, exist_ok=True)
        for name in names:
            src = RESULTS / task / name
            if src.exists():
                shutil.copy2(src, dst / name)
                print(f"{task}/{name}")
            else:
                print(f"missing: {src}")
    timing_table().to_csv(ROOT / "paper_results" / "embedding_timing.csv", index=False)
    print("embedding_timing.csv")
