"""Compute frozen-model embeddings of every signal used in the three tasks.

    python scripts/embed.py --models chronos2 tirex              # all datasets, two models
    python scripts/embed.py nasa --models timesfm sundial --device mps
    ~/miniconda3/envs/gwtsfm-moirai/bin/python scripts/embed.py --models moirai2

Devices used for the paper: the original six models on cpu; TimesFM 2.5 and Sundial on the
Apple GPU (mps; validated against cpu by check_mps.py); Moirai 2 on cpu, in its own
environment (uni2ts pins older torch and numpy). Mantis is refused on mps.

Datasets (input -> output folder under data/embeddings/):
    gwtcw            GW-TCW signals x and their sign-flipped copies -x  -> gwtcw/<model>.npz
                     (arrays 'pos' and 'neg'; first of the 10 repeated acquisitions only,
                     unless --all-repeats)
    nasa             NASA signals, first 1,024 samples               -> nasa/<model>.npy
    ogw1_residuals   OGW-1 damage residuals R                        -> ogw1_residuals/<model>.npy
    ogw1_baselines   OGW-1 drift residuals B                         -> ogw1_baselines/<model>.npy

Each signal array is divided by its overall standard deviation first (one scale per
dataset, so relative amplitudes are kept). The .npy files keep the leading shape of the
input array, e.g. (62, 7, 36, d) for NASA, and are stored in half precision. Existing
files are skipped, so an interrupted run can simply be restarted. Every file gets a line in
<folder>/timing.jsonl: model, seconds, number of signals, dimension and device. This is the
slow step of the project: hours on a CPU for all models and datasets.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gwtsfm import embed  # noqa: E402
from gwtsfm.config import DATA, EMBEDDINGS, MODELS, PAPER_MODELS  # noqa: E402

# dataset -> (file, array name, samples to keep, cut MOMENT/Mantis input into native-rate windows)
SOURCES = {
    "nasa": (DATA / "nasa" / "layup2.npz", "X", 1024, True),
    "ogw1_residuals": (DATA / "ogw1" / "residuals.npz", "R", None, True),
    "ogw1_baselines": (DATA / "ogw1" / "residuals.npz", "B", None, True),
}


def gwtcw_signals(all_repeats: bool = False) -> np.ndarray:
    """GW-TCW healthy then damaged signals (n, 1000), scaled to unit standard deviation.

    Rows come in blocks of 120 = 10 repeated acquisitions x 12 sensor paths. The repeats
    are near copies, so by default only the first acquisition of each configuration is
    kept (312 signals).
    """
    z = np.load(DATA / "gwtcw" / "gwtcw.npz")
    X = np.concatenate([z["B"], z["D"]]).astype(np.float32)
    X = X / X.std()
    if not all_repeats:
        # row r is repeat (r mod 120) // 12 of its configuration; keep repeat 0
        X = X[np.arange(len(X)) % 1560 % 120 // 12 == 0]
    return X


def array_signals(dataset: str) -> tuple[np.ndarray, tuple]:
    """Signals of a NASA or OGW-1 array as rows (n, L), plus the leading shape to restore."""
    path, key, length, _ = SOURCES[dataset]
    X = np.load(path)[key]
    lead = X.shape[:-1]
    X = X.reshape(-1, X.shape[-1])[:, :length]
    return (X / X.std()).astype(np.float32), lead


def one_model_per_process(models, device) -> bool:
    """On an accelerator, rerun this script once per model, each in its own process.

    Only one model may run on mps per process (see gwtsfm.embed). Returns True if the
    models were run that way, in which case the caller has nothing left to do.
    """
    if str(device) == "cpu" or len(models) <= 1:
        return False
    argv, skip = [], False
    for a in sys.argv[1:]:                    # drop --models and its values
        if a == "--models":
            skip = True
            continue
        if skip and not a.startswith("--"):
            continue
        skip = False
        argv.append(a)
    for key in models:
        print(f"=== {key} in its own process", flush=True)
        subprocess.run([sys.executable, sys.argv[0], *argv, "--models", key], check=False)
    return True


def log_time(folder: Path, model, seconds, n, dim):
    """Append one line to <folder>/timing.jsonl, with the device the model ran on."""
    with open(folder / "timing.jsonl", "a") as fh:
        fh.write(json.dumps({"model": model.name, "seconds": seconds, "n": n, "dim": dim,
                             "device": str(model.device)}) + "\n")


def main():
    """Embed every requested dataset with every requested model (skipping files on disk)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=["gwtcw", *SOURCES],
                    choices=["gwtcw", *SOURCES])
    ap.add_argument("--models", nargs="+", default=list(PAPER_MODELS), choices=list(MODELS))
    ap.add_argument("--all-repeats", action="store_true",
                    help="GW-TCW: embed all 3,120 signals (needed only for the leaky-split check)")
    ap.add_argument("--device", default="cpu",
                    help="torch device, e.g. cuda or mps (default cpu)")
    args = ap.parse_args()
    if one_model_per_process(args.models, args.device):
        return

    for dataset in args.datasets:
        folder = EMBEDDINGS / dataset
        folder.mkdir(parents=True, exist_ok=True)
        if dataset == "gwtcw":
            X = gwtcw_signals(args.all_repeats)
        else:
            X, lead = array_signals(dataset)
        for key in args.models:
            out = folder / (f"{key}.npz" if dataset == "gwtcw" else f"{key}.npy")
            if out.exists():
                print(f"[skip] {dataset}/{out.name} exists", flush=True)
                continue
            try:
                if dataset == "gwtcw":
                    # GW-TCW: embed x and -x (for the sign-symmetric heads of Task 1)
                    model = embed.get(key, device=args.device)   # resample to 512 for MOMENT/Mantis
                    Zp, t1 = model(X)
                    Zn, t2 = model(-X)
                    np.savez(out, pos=Zp, neg=Zn)
                    log_time(folder, model, t1 + t2, 2 * len(X), Zp.shape[1])
                else:
                    # NASA and OGW-1: one embedding per signal, reshaped back to the array's leading shape
                    model = embed.get(key, segment=SOURCES[dataset][3], device=args.device)
                    Z, t = model(X)
                    np.save(out, Z.reshape(*lead, -1).astype(np.float16))
                    log_time(folder, model, t, len(X), Z.shape[1])
                print(f"[done] {dataset}/{out.name}", flush=True)
            # a failing model is reported and skipped, so the other models still run
            except Exception:
                print(f"[FAIL] {dataset}/{key}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
