"""Extended experiments: does Apple's GPU backend (torch "mps") give the same embeddings as cpu?

Two checks per model (the eight models that run in the main environment; Moirai 2 runs on
cpu only):
  1. numerics  relative difference ||z_mps - z_cpu|| / ||z_cpu|| per signal, on 256 real
               signals of each dataset (GW-TCW, NASA, OGW-1 residuals), and the speed of both
  2. downstream  NASA (Task 2) embedded completely on mps; the same-path detector is run on
               the cpu and the mps embeddings with the same reference draws, and the AUCs compared

Mantis is refused on mps by gwtsfm.embed; here it is built directly to show why.

Outputs in results/ext_mps/: numerics.csv, downstream_task2.csv (rows of the models checked
are replaced, other rows kept). NASA embeddings for the comparison: the main embeddings in
data/embeddings/nasa/ and a second copy on the other device, in data/embeddings_mps/nasa/
(the six original models, embedded on cpu for the paper) or data/embeddings_cpu/nasa/
(TimesFM 2.5 and Sundial, embedded on mps for the paper).

    python scripts/check_mps.py                          # all eight
    python scripts/check_mps.py --models timesfm sundial
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gwtsfm import embed  # noqa: E402
from gwtsfm.config import DATA, EMBEDDINGS, PAPER_MODELS, RESULTS  # noqa: E402
from embed import array_signals, gwtcw_signals, one_model_per_process  # noqa: E402  (scripts/embed.py)
from task2_nasa import DAMAGED_CYCLES, HEALTHY_MAX_CYCLES, evaluation_plans, same_path_distance  # noqa: E402

OUT = RESULTS / "ext_mps"
MPS_EMB = DATA / "embeddings_mps"
CPU_EMB = DATA / "embeddings_cpu"
MPS_MAIN = ("timesfm", "sundial")    # main embeddings made on mps (scripts/embed.py --device mps)
CHECKED = [k for k in PAPER_MODELS if k != "moirai2"]


def get_model(key, segment, device):
    """embed.get, except that Mantis is also built on mps (bypassing the guard on purpose)."""
    if key == "mantis" and device == "mps":
        from mantis.architecture import Mantis8M
        from mantis.trainer import MantisTrainer
        e = embed.MantisEmb()
        e.device, e.segment = "mps", segment
        e.tr = MantisTrainer(device="mps", network=Mantis8M(device="mps").from_pretrained(e.hf_id))
        return e
    return embed.get(key, segment=segment, device=device)


def timed(model, X):
    """Embed X after a short warm-up, so that the timing excludes kernel compilation."""
    model(X[:8])                       # warm-up (kernel compilation on mps)
    Z, t = model(X)
    return Z, t


def numerics(models, n=256):
    """Relative embedding difference between mps and cpu, on n random signals per dataset."""
    rng = np.random.default_rng(0)
    data = {"gwtcw": (gwtcw_signals(), False)}
    for d in ["nasa", "ogw1_residuals"]:
        X, _ = array_signals(d)
        data[d] = (X, True)
    rows = []
    for key in models:
        for d, (X, seg) in data.items():
            Xs = X[np.sort(rng.choice(len(X), min(n, len(X)), replace=False))]
            Zc, tc = timed(get_model(key, seg, "cpu"), Xs)
            Zm, tm = timed(get_model(key, seg, "mps"), Xs)
            # relative difference per signal: |z_mps - z_cpu| / |z_cpu|
            rel = np.linalg.norm(Zm - Zc, axis=1) / np.linalg.norm(Zc, axis=1)
            rows.append(dict(model=PAPER_MODELS[key], dataset=d, n=len(Xs), rel_median=np.median(rel),
                             rel_max=rel.max(), ms_per_signal_cpu=1e3 * tc / len(Xs),
                             ms_per_signal_mps=1e3 * tm / len(Xs)))
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def downstream(models):
    """Task 2 same-path detector on cpu vs mps embeddings of NASA (same reference draws)."""
    z = np.load(DATA / "nasa" / "layup2.npz")
    specimen, cycles = z["specimen"], z["cycles"]
    healthy = cycles <= HEALTHY_MAX_CYCLES
    plans = evaluation_plans(specimen, healthy, 5, np.random.default_rng(0))
    X, lead = array_signals("nasa")
    (MPS_EMB / "nasa").mkdir(parents=True, exist_ok=True)
    rows = []
    for key in models:
        name = PAPER_MODELS[key]
        if key == "mantis":
            continue                   # wrong on mps (see numerics.csv)
        # the main embeddings are reused for the device they were made on; the other device is computed here
        files = {"cpu": (CPU_EMB if key in MPS_MAIN else EMBEDDINGS) / "nasa" / f"{key}.npy",
                 "mps": (EMBEDDINGS if key in MPS_MAIN else MPS_EMB) / "nasa" / f"{key}.npy"}
        for dev, f in files.items():
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                Z, t = get_model(key, True, dev)(X)
                np.save(f, Z.reshape(*lead, -1).astype(np.float16))
                print(f"{key}: NASA on {dev} in {t / 60:.1f} min", flush=True)
        F = {dev: np.load(f).astype(np.float32) for dev, f in files.items()}
        for setting, draw, s, ref, test in plans:
            lab = np.where(cycles[test] <= HEALTHY_MAX_CYCLES, 0, np.where(cycles[test] == DAMAGED_CYCLES, 1, -1))
            m = lab >= 0
            row = dict(model=name, setting=setting, draw=draw, specimen=s)
            for dev, Fd in F.items():
                S = same_path_distance(Fd[ref], Fd[test])
                y = np.repeat(lab[m], S.shape[1] * S.shape[2])
                row[f"auc_{dev}"] = roc_auc_score(y, S[m].ravel())
                meas = S.reshape(len(test), -1).mean(1)
                row[f"detected_{dev}"] = float(meas[lab == 1].min() > meas[lab == 0].max())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    """Run the numerics and downstream checks for the chosen models, one model per process."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=["numerics", "downstream"])
    ap.add_argument("--models", nargs="+", default=CHECKED, choices=CHECKED)
    args = ap.parse_args()
    if one_model_per_process(args.models, "mps"):    # one model on mps per process
        return
    OUT.mkdir(parents=True, exist_ok=True)

    def save(df, name):                # replace the rows of the models just checked
        """Write df to OUT/name, replacing earlier rows of the same models."""
        f = OUT / name
        if f.exists():
            old = pd.read_csv(f)
            df = pd.concat([old[~old.model.isin(df.model.unique())], df], ignore_index=True)
        df.to_csv(f, index=False)
        return df

    if "numerics" in args.only:
        save(numerics(args.models), "numerics.csv")
    if "downstream" in args.only:
        D = save(downstream(args.models), "downstream_task2.csv")
        print(D.groupby(["model", "setting"])[["auc_cpu", "auc_mps", "detected_cpu", "detected_mps"]]
              .mean().round(4).to_string())


if __name__ == "__main__":
    main()
