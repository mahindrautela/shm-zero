"""One configuration of the latency study, run in its own process (benchmark.py starts it).

    python latency/worker.py --table 4 --method moirai2 --threads 1 --pass latency --out runs.jsonl

A decision starts when a complete scan, as recorded, is in memory, and ends with the
method's output: P(damaged) for Table 3, the measurement's damage score for Table 4, the
damage zone for Table 5. It includes preparing the input (cropping, scaling, decimating,
subtracting the healthy baseline), the embedding, and the task computation (head, distance
to the references, damage indices). References and heads were fixed in advance by
prepare.py and are only applied here (the paper's definition, Appendix "What remains to be
measured on CPUs?").

Passes, each in a fresh process so that one does not disturb the other:
  memory   peak resident memory of the whole process during three decisions (sampled every
           millisecond, and the operating system's peak counter), plus the memory after start-up
           and after loading the model, the references and the scans
  latency  wall-clock time of every decision after two warm-up decisions: at least --min-reps
           and up to --reps decisions, stopping after --max-seconds once --min-reps are done

The run is CPU only (no GPU is visible: CUDA_VISIBLE_DEVICES is empty and the models are
loaded on "cpu"), uses --threads threads in every thread pool, and is pinned to --cpus.
Each decision's output is compared with the main pipeline's (stored by prepare.py). One
JSON line is appended to --out.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (standard library, psutil and gwtsfm.config only)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=int, required=True, choices=list(common.TABLES))
    ap.add_argument("--method", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--cpus", type=int, nargs="*", default=None, help="logical CPUs to pin to")
    ap.add_argument("--pass", dest="pass_", choices=["memory", "latency"], default="latency")
    ap.add_argument("--batch", type=int, default=64, help="signals per forward pass (64 as in the pipeline)")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--min-reps", type=int, default=5)
    ap.add_argument("--max-seconds", type=float, default=300.0)
    ap.add_argument("--out", default=str(common.OUT / "runs.jsonl"))
    return ap.parse_args()


# ------------------------------------------------------------------------------- models
def load_model(key, segment, threads):
    """A frozen model of gwtsfm.embed on the CPU, with this run's thread budget."""
    import torch
    torch.set_num_threads(threads)
    with contextlib.suppress(RuntimeError):
        torch.set_num_interop_threads(1)
    from gwtsfm import embed
    embed._torch = lambda: torch          # gwtsfm.embed would otherwise switch to every core
    return embed.get(key, segment=segment, device="cpu")


class Decider:
    """The scans of one table and the decision of one method on them."""

    kind = "score"                        # "probability", "score" or "zone": how outputs are compared

    def n_scans(self):
        return len(self.expected)

    def compare(self, out, j):
        """(absolute difference from the pipeline's output, same decision as the pipeline)."""
        import numpy as np
        e = self.expected[j]
        if self.kind == "zone":
            return float(np.max(np.abs(out - e))), bool(out.argmax() == e.argmax())
        if self.kind == "probability":
            return float(abs(out - e)), bool((out > 0.5) == (e > 0.5))
        return float(abs(out - e) / abs(e)), None              # Table 4: relative difference


def timed():
    """A stopwatch: call it to get the seconds since the previous call."""
    t = [time.perf_counter()]

    def lap():
        now = time.perf_counter()
        dt, t[0] = now - t[0], now
        return dt
    return lap


# ---------------------------------------------------------------------- Table 3 (Task 1)
class Table3(Decider):
    """GW-TCW: one signal -> P(damaged), averaged over x and -x (sign-symmetric heads)."""

    kind = "probability"

    def __init__(self, method, threads, batch):
        import numpy as np
        folder = common.BUNDLE / "table3"
        c = np.load(folder / "common.npz")
        self.scale = c["scale"]
        self.scans_file = folder / "scans.npy"
        self.p = dict(np.load(folder / f"{method}.npz"))
        self.expected = self.p["expected"]
        self.method, self.batch = method, batch
        if method in common.TSFM:
            self.model = load_model(method, False, threads)     # MOMENT/Mantis: resampled to 512
            self.n_signals = 2
        elif method == "minirocket":
            import pickle
            with open(folder / "minirocket.pkl", "rb") as fh:
                m = pickle.load(fh)
            self.rocket, self.clf = m["rocket"], m["clf"]
            self.rocket.n_jobs = self.rocket._n_jobs = threads   # numba threads for the transform
            self.n_signals = 2
        elif method == "cnn":
            import torch
            torch.set_num_threads(threads)
            from gwtsfm.baselines import cnn_1d
            self.net = cnn_1d(int(self.p["length"]), 1)
            self.net.load_state_dict(torch.load(folder / "cnn.pt"))
            self.net.eval()
            self.n_signals = 2
        else:
            self.n_signals = 1

    def load_scan(self, j):
        import numpy as np
        return np.array(np.load(self.scans_file, mmap_mode="r")[j])

    def decide(self, scan, j):
        import numpy as np
        lap = timed()
        x = scan / self.scale                                  # unit-std scale of the dataset
        if self.method == "fft_lr":
            F = np.abs(np.fft.rfft(x[None], axis=1))[:, :200]  # identical for x and -x
            prep = lap()
            p = common.logistic_proba(F, self.p)[0, 1]
            return p, dict(prep=prep, embed=0.0, head=lap())
        X = np.stack([x, -x])
        prep = lap()
        if self.method in common.TSFM:
            Z, _ = self.model(X, batch=self.batch)
            emb = lap()
            p = common.logistic_proba(Z, self.p)[:, 1].mean()
        elif self.method == "minirocket":
            F = self.rocket.transform(X[:, None, :])
            emb = lap()
            p = 1 / (1 + np.exp(-self.clf.decision_function(F).mean()))
        else:                                                  # 1D-CNN, end to end
            import torch
            with torch.no_grad():
                p = float(torch.sigmoid(self.net(torch.from_numpy(X)[:, None, :])[:, 0]).mean())
            emb = lap()
        return float(p), dict(prep=prep, embed=emb, head=lap())


# ---------------------------------------------------------------------- Table 4 (Task 2)
class Table4(Decider):
    """NASA: one measurement (7 frequencies x 36 paths) -> its damage score (mean over 252)."""

    def __init__(self, method, threads, batch):
        import numpy as np
        folder = common.BUNDLE / "table4"
        c = np.load(folder / "common.npz")
        self.emb_scale, self.raw_scale, self.L = c["emb_scale"], c["raw_scale"], int(c["length"])
        self.scans_file = folder / "scans.npy"
        self.p = dict(np.load(folder / f"{method}.npz"))
        self.expected = self.p["expected"]
        self.method, self.batch = method, batch
        self.n_signals = 252
        if method in common.TSFM:
            self.model = load_model(method, True, threads)      # MOMENT/Mantis: two 512-sample windows

    def load_scan(self, j):
        import numpy as np
        return np.array(np.load(self.scans_file, mmap_mode="r")[j])

    def decide(self, scan, j):
        import numpy as np
        lap = timed()
        x = scan[..., :self.L]                                 # (7, 36, 1024): first 0.85 ms
        m, p = self.method, self.p
        if m in common.TSFM:
            X = np.ascontiguousarray(x.reshape(-1, self.L) / self.emb_scale, dtype=np.float32)
            prep = lap()
            F = self.model(X, batch=self.batch)[0].reshape(*x.shape[:2], -1)
            emb = lap()
        else:
            F = np.abs(np.fft.rfft(x, axis=-1)).astype(np.float32) if m == "fft" else x / self.raw_scale
            prep, emb = lap(), 0.0
        if m == "residual_energy":
            s = ((F - p["mu"]) ** 2).sum(-1) / (p["mu"] ** 2).sum(-1)
        elif m == "one_minus_rho":
            xc, mc = F - F.mean(-1, keepdims=True), p["mu"] - p["mu"].mean(-1, keepdims=True)
            s = 1 - (xc * mc).sum(-1) / np.sqrt((xc ** 2).sum(-1) * (mc ** 2).sum(-1))
        else:                                                  # same-path distance (Eq. 1)
            s = np.sqrt((((F - p["mu"]) / p["sd"]) ** 2).mean(-1))
        return float(s.mean()), dict(prep=prep, embed=emb, head=lap())


# ---------------------------------------------------------------------- Table 5 (Task 3)
class Table5(Decider):
    """OGW-1: one damage case recorded at 40, 60 and 80 kHz (10 MHz files) -> damage zone."""

    kind = "zone"

    def __init__(self, method, threads, batch):
        import numpy as np
        from gwtsfm.ogw import CROSS_PATHS, decimate
        self.cross, self.decimate = CROSS_PATHS, decimate
        self.folder = common.BUNDLE / "table5"
        c = dict(np.load(self.folder / "common.npz"))
        self.c = c
        self.p = dict(np.load(self.folder / f"{method}.npz"))
        self.expected = self.p["expected"]
        self.method, self.batch = method, batch
        self.n_signals = 36 * len(c["freqs"])
        if method in common.TSFM:
            self.model = load_model(method, True, threads)

    def load_scan(self, j):
        import numpy as np
        k = int(self.c["positions"][j])
        return [np.load(self.folder / "scans" / f"D{k:02d}_f{f}.npy") for f in self.c["freqs"]]

    def decide(self, scan, j):
        import numpy as np
        lap = timed()
        c, p, q = self.c, self.p, int(self.c["phase"][j])     # q: recording phase of this case
        n = int(c["length"])
        R = np.stack([self.decimate(x[self.cross], int(c["factor"][fi]))[:, c["onset"][fi]:c["onset"][fi] + n]
                      - c["phase_mean"][fi, q] for fi, x in enumerate(scan)])   # (F, 36, 512) residuals
        if self.method in common.TSFM:
            X = np.ascontiguousarray((R / c["scale"]).reshape(-1, n), dtype=np.float32)
            prep = lap()
            Z = self.model(X, batch=self.batch)[0].reshape(len(R), R.shape[1], -1)
            emb = lap()
            DI = [np.linalg.norm((Z[fi] - p["mu_std"][fi]) / p["sd_std"][fi] - p["mu_phase"][fi, q], axis=-1)
                  / p["spread"][fi, q] for fi in range(len(R))]
        else:                                                  # residual energy
            prep, emb = lap(), 0.0
            DI = [(R[fi] ** 2).mean(-1) / p["drift"][fi, q] for fi in range(len(R))]
        F = np.concatenate([np.log(np.maximum(d, 1e-6)) for d in DI])[None]   # log-DI map, 108 values
        return common.logistic_proba(F, p)[0], dict(prep=prep, embed=emb, head=lap())


# ---------------------------------------------------------------------------------- main
def main():
    args = parse_args()
    env = common.cpu_only_env(args.threads, {})
    os.environ.update(env)                # thread pools and no GPU, before numpy or torch load
    import psutil
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    rss_start = common.rss()

    t0 = time.perf_counter()
    d = {3: Table3, 4: Table4, 5: Table5}[args.table](args.method, args.threads, args.batch)
    load_s = time.perf_counter() - t0

    rec = dict(table=args.table, method=args.method, name=common.NAMES.get(args.method, args.method),
               threads=args.threads, cpus=args.cpus, **{"pass": args.pass_}, batch=args.batch,
               n_signals=d.n_signals, load_s=load_s, rss_start_mb=rss_start / 2 ** 20)
    diffs, same = [], []

    def run(j, scan):
        out, st = d.decide(scan, j)
        diff, ok = d.compare(out, j)
        diffs.append(diff)
        if ok is not None:
            same.append(ok)
        return st

    if args.pass_ == "memory":
        scans = [d.load_scan(j % d.n_scans()) for j in range(3)]
        rec["rss_loaded_mb"] = common.rss() / 2 ** 20
        with common.PeakMemory() as pm:
            for j, scan in enumerate(scans):
                run(j % d.n_scans(), scan)
        rec["peak_mb"] = pm.peak / 2 ** 20
        rec["peak_source"] = "os counter" if pm.after > pm.before else "sampled"
    else:
        scans = [d.load_scan(j) for j in range(d.n_scans())]
        for i in range(args.warmup):
            run(i % len(scans), scans[i % len(scans)])
        times, stages, start, i = [], [], time.perf_counter(), 0
        while i < args.reps and (i < args.min_reps or time.perf_counter() - start < args.max_seconds):
            j = i % len(scans)
            t = time.perf_counter()
            stages.append(run(j, scans[j]))
            times.append(time.perf_counter() - t)
            i += 1
        import numpy as np
        ms = 1e3 * np.array(times)
        rec.update(reps=len(ms), median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                   mean_ms=float(ms.mean()), min_ms=float(ms.min()), max_ms=float(ms.max()),
                   **{f"{k}_ms": float(np.median([1e3 * s[k] for s in stages])) for k in ("prep", "embed", "head")})

    import numpy as np
    torch = sys.modules.get("torch")
    rec.update(max_diff=float(np.max(diffs)), same_decision=(float(np.mean(same)) if same else None),
               torch_threads=torch.get_num_threads() if torch else None,
               cuda_available=bool(torch.cuda.is_available()) if torch else False,
               numpy=np.__version__, torch=torch.__version__ if torch else None,
               time=time.strftime("%Y-%m-%dT%H:%M:%S"), **common.platform_info())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps({k: rec.get(k) for k in ("table", "method", "threads", "pass", "peak_mb", "median_ms",
                                              "p95_ms", "reps", "max_diff", "same_decision")}), flush=True)


if __name__ == "__main__":
    main()
