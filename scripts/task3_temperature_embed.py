"""Task 3 under temperature change, step 2: frozen embeddings of the residuals.

Input: data/ogw_temp/task3t_inputs.npz from task3_temperature_prepare.py (test residuals R and drift
residuals D for every compensation variant and reference spacing, already scaled as the
OGW-1 inputs of Task 3).

Every array is embedded exactly as the OGW-1 residuals are for Task 3 (scripts/embed.py with
segment=True: 512 samples, one native-rate window for MOMENT and Mantis). Devices as for the
paper: the Apple GPU (mps) for the models validated there, cpu for Mantis (wrong on mps) and
Moirai 2 (cpu only, own environment).

Output: data/embeddings/task3t/<model>.npz with the keys of the input file (float16), and a
line per model in data/embeddings/task3t/timing.jsonl (seconds, signals, dimension, device).
Existing files are skipped.

    python scripts/task3_temperature_embed.py                 # the eight models of the main environment
    ~/miniconda3/envs/gwtsfm-moirai/bin/python scripts/task3_temperature_embed.py --models moirai2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gwtsfm import embed  # noqa: E402
from gwtsfm.config import DATA, EMBEDDINGS, PAPER_MODELS  # noqa: E402
from embed import log_time, one_model_per_process  # noqa: E402  (scripts/embed.py)

INPUTS = DATA / "ogw_temp" / "task3t_inputs.npz"
FOLDER = EMBEDDINGS / "task3t"
CPU_ONLY = {"mantis", "moirai2"}


def main():
    """Embed every residual array of task3t_inputs.npz with each model, one file per model."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=[k for k in PAPER_MODELS if k != "moirai2"],
                    choices=list(PAPER_MODELS))
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    if one_model_per_process(args.models, args.device):
        return
    z = np.load(INPUTS)
    # R__<variant>__<spacing>: test residuals; D__...: drift residuals
    keys = [k for k in z.files if k.startswith(("R__", "D__"))]
    FOLDER.mkdir(parents=True, exist_ok=True)
    for key in args.models:
        out = FOLDER / f"{key}.npz"
        if out.exists():
            print(f"[skip] {out.name}", flush=True)
            continue
        model = embed.get(key, segment=True, device="cpu" if key in CPU_ONLY else args.device)
        t0, n, res = time.time(), 0, {}
        # each array is (measurements, 36 paths, 512); embed all signals, keep the leading shape
        for k in keys:
            A = z[k]
            Z, _ = model(A.reshape(-1, A.shape[-1]))
            res[k] = Z.reshape(*A.shape[:2], -1).astype(np.float16)
            n += len(Z)
        np.savez(out, **res)
        log_time(FOLDER, model, time.time() - t0, n, Z.shape[1])
        print(f"[done] {key}: {n} signals in {(time.time() - t0) / 60:.1f} min on {model.device}", flush=True)


if __name__ == "__main__":
    main()
