"""Parameters of each loaded checkpoint and its embedding size (Table 2 of the paper).

For every model the checkpoint is loaded through gwtsfm.embed, exactly as for the
experiments, and the parameters of the loaded network are counted (for Sundial the whole
checkpoint, backbone and flow-matching head; only the backbone is used). The embedding size
is read from the GW-TCW embeddings (one 512-sample window for MOMENT and Mantis).

Output: results/models/models.csv (rows of the models counted are replaced, others kept).

    python scripts/count_parameters.py                    # the eight models of the main env
    ~/miniconda3/envs/gwtsfm-moirai/bin/python scripts/count_parameters.py --models moirai2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gwtsfm import embed  # noqa: E402
from gwtsfm.config import EMBEDDINGS, PAPER_MODELS, RESULTS  # noqa: E402

# the torch module holding each model's weights, as loaded by gwtsfm.embed
NETWORK = {
    "chronos2": lambda e: e.pipe.model,
    "chronos_bolt": lambda e: e.pipe.model,
    "tirex": lambda e: e.m.model,
    "moment": lambda e: e.m,
    "mantis": lambda e: e.tr.network,
    "ttm": lambda e: e.m,
    "timesfm": lambda e: e.m,
    "sundial": lambda e: e.full,
    "moirai2": lambda e: e.mod,
}


def main():
    """Count the parameters of each model and merge the rows into results/models/models.csv."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=[k for k in PAPER_MODELS if k != "moirai2"],
                    choices=list(PAPER_MODELS))
    args = ap.parse_args()
    out = RESULTS / "models" / "models.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in args.models:
        e = embed.get(key)
        net = NETWORK[key](e)
        n = sum(p.numel() for p in net.parameters())
        dim = int(np.load(EMBEDDINGS / "gwtcw" / f"{key}.npz")["pos"].shape[1])
        rows.append(dict(key=key, model=PAPER_MODELS[key], checkpoint=e.hf_id,
                         revision=getattr(e, "revision", ""), parameters=int(n), dim=dim))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out, keep_default_na=False)
        df = pd.concat([old[~old.key.isin(df.key)], df], ignore_index=True)
    df["order"] = df.key.map({k: i for i, k in enumerate(PAPER_MODELS)})
    df.sort_values("order").drop(columns="order").to_csv(out, index=False)


if __name__ == "__main__":
    main()
