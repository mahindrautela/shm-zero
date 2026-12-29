"""Tables 3, 4 and 5 of the paper with two more columns: peak RAM and latency per decision.

The accuracy columns are recomputed from the result tables of the main pipeline
(results/task1_gwtcw, results/task2_nasa, results/task3_ogw1), exactly as in the paper.
The two new columns come from results/latency/runs.jsonl, for one CPU and one thread
budget (--threads, default 1): peak resident memory of the process during a decision (MB),
and the median wall-clock time of a decision (ms).

Outputs in results/latency/:
    summary.csv        every measured configuration: peak RAM, median / p95 / mean latency,
                       time per stage, model loading time, agreement with the pipeline
    table3.csv ...     the rows of Tables 3, 4 and 5 with the two new columns
    tables.tex         the three tables in the paper's layout, ready to paste

    python latency/tables.py                   # 1 thread, the CPU of this machine
    python latency/tables.py --threads 8 --cpu "Apple M3 Ultra"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import OUT, PAPER_MODELS  # noqa: E402

RESULTS = common.RESULTS

# Row order and short names of the paper's tables.
SHORT = {"chronos2": "Chronos-2", "chronos_bolt": "Chronos-Bolt", "tirex": "TiRex", "moment": "MOMENT",
         "mantis": "Mantis", "ttm": "TTM-R2", "timesfm": "TimesFM~2.5", "sundial": "Sundial",
         "moirai2": "Moirai~2", "minirocket": "MiniRocket + ridge", "fft_lr": "\\fft{} + logistic reg.",
         "cnn": "1D-CNN", "one_minus_rho": "$1-\\rho$", "residual_energy": "Residual energy",
         "raw": "Raw signal", "fft": "\\fft{}"}
ORDER = {3: ["moment", "tirex", "sundial", "chronos_bolt", "chronos2", "moirai2", "mantis", "timesfm", "ttm",
             None, "minirocket", "fft_lr", "cnn"],
         4: ["moirai2", "sundial", "mantis", "chronos_bolt", "tirex", "timesfm", "chronos2", "ttm", "moment",
             None, "one_minus_rho", "residual_energy", "raw", "fft"],
         5: ["tirex", "moment", "timesfm", "sundial", "mantis", "chronos_bolt", "chronos2", "ttm", "moirai2",
             None, "residual_energy"]}


# ------------------------------------------------------------------------- measurements
def summary(runs: Path) -> pd.DataFrame:
    """One row per (CPU, table, method, threads): the memory pass and the latency pass side by side."""
    R = pd.DataFrame([json.loads(line) for line in runs.read_text().splitlines()])
    keys = ["cpu", "table", "method", "threads"]
    R = R.sort_values("time").drop_duplicates(keys + ["pass"], keep="last")   # latest run of each
    mem = R[R["pass"] == "memory"][keys + ["peak_mb", "rss_start_mb", "rss_loaded_mb", "load_s"]]
    lat = R[R["pass"] == "latency"][keys + ["name", "n_signals", "reps", "median_ms", "p95_ms", "mean_ms",
                                            "prep_ms", "embed_ms", "head_ms", "max_diff", "same_decision",
                                            "torch_threads", "cuda_available", "torch", "os", "on_ac_power"]]
    return lat.merge(mem, on=keys, how="outer").sort_values(keys)


# --------------------------------------------------------------------------- accuracies
def accuracy(n: int) -> pd.DataFrame:
    """The paper's accuracy columns of table n, one row per method key."""
    rows = {}
    if n == 3:
        c = pd.read_csv(RESULTS / "task1_gwtcw" / "cv_metrics.csv")
        c = c[c["mode"] == "sign-symmetric"]
        src = {**{k: (PAPER_MODELS[k], "logistic regression") for k in common.TSFM},
               "minirocket": ("MiniRocket", "ridge"), "fft_lr": ("|FFT| spectrum", "logistic regression"),
               "cnn": ("1D-CNN (reference notebook)", "end-to-end")}
        for key, (method, head) in src.items():
            g = c[(c.method == method) & (c["head"] == head)]
            if len(g):
                rows[key] = dict(auc=g.auc.mean(), auc_sd=g.auc.std(), bacc=g.bacc.mean())
    elif n == 4:
        s = pd.read_csv(RESULTS / "task2_nasa" / "signal_auc.csv")
        m = pd.read_csv(RESULTS / "task2_nasa" / "measurement_auc.csv")
        src = {**{k: (PAPER_MODELS[k], "same-path distance") for k in common.TSFM},
               "raw": ("Raw signal", "same-path distance"), "fft": ("|FFT| spectrum", "same-path distance"),
               "residual_energy": ("Raw signal", "baseline subtraction (residual energy)"),
               "one_minus_rho": ("Raw signal", "baseline subtraction (1 - correlation)")}
        for key, (method, det) in src.items():
            g = s[(s.method == method) & (s.detector == det)]
            h = m[(m.method == method) & (m.detector == det)]
            if not len(g):
                continue
            w, x = g[g.setting == "within-specimen"], g[g.setting == "cross-specimen"]
            hw, hx = h[h.setting == "within-specimen"], h[h.setting == "cross-specimen"]
            rows[key] = dict(within=w.auc_signal.mean(), within_sd=w.auc_signal.std(),
                             within_success=f"{int(hw.detected_zero_fa.sum())}/{len(hw)}",
                             across=x.auc_signal.mean(), across_success=f"{int(hx.detected_zero_fa.sum())}/{len(hx)}")
    else:
        t = pd.read_csv(RESULTS / "task3_ogw1" / "network_localisation.csv")
        t = t[t.approach == "logistic regression on DI map"]
        src = {**{k: PAPER_MODELS[k] for k in common.TSFM}, "residual_energy": "Residual energy (physics)"}
        for key, method in src.items():
            g = t[t.method == method].set_index("freq").acc
            if len(g):
                rows[key] = {f"acc_{'all' if f == 0 else f}": g[f] for f in g.index}
    return pd.DataFrame.from_dict(rows, orient="index")


# ------------------------------------------------------------------------------- output
def fmt_ms(v):
    """Latency in ms with about three significant digits; '--' if not measured."""
    if v is None or not np.isfinite(v):
        return "--"
    return f"{v:,.0f}".replace(",", "{,}") if v >= 100 else (f"{v:.1f}" if v >= 1 else f"{v:.2f}")


def fmt_mb(v):
    return "--" if v is None or not np.isfinite(v) else f"{v:,.0f}".replace(",", "{,}")


def latex(n: int, T: pd.DataFrame, cpu: str, threads: int) -> str:
    """Table n in the paper's layout, with the columns Peak RAM (MB) and Latency (ms)."""
    def pm(v, sd):
        return f"{v:.2f}\\,{{\\scriptsize$\\pm${sd:.2f}}}"

    head = {3: ("@{}lccrr@{}", "Features or method & ROC-AUC & Bal.\\ accuracy & RAM (MB) & Latency (ms) \\\\"),
            4: ("@{}lccccrr@{}", " & \\multicolumn{2}{c}{Within specimen} & \\multicolumn{2}{c}{Across specimens} & & \\\\\n"
                "    \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
                "    Method & AUC & success rate & AUC & success rate & RAM (MB) & Latency (ms) \\\\"),
            5: ("@{}lccccrr@{}", "Damage index & 40 kHz & 60 kHz & 80 kHz & All & RAM (MB) & Latency (ms) \\\\")}[n]
    lines = [f"% Table {n}: {common.TABLES[n]['task']}. Peak RAM and median latency per decision "
             f"({common.TABLES[n]['decision']}) on {cpu}, {threads} thread(s), CPU only.",
             "\\begin{tabular}{" + head[0] + "}", "    \\toprule", "    " + head[1], "    \\midrule"]
    for key in ORDER[n]:
        if key is None:
            lines.append("    \\midrule")
            continue
        if key not in T.index:
            continue
        r = T.loc[key]
        if n == 3:
            cells = [pm(r.auc, r.auc_sd), f"{r.bacc:.2f}"]
        elif n == 4:
            cells = [pm(r.within, r.within_sd), r.within_success, f"{r.across:.2f}", r.across_success]
        else:
            cells = [f"{r.get(f'acc_{f}', np.nan):.2f}" for f in (40, 60, 80, "all")]
        cells += [fmt_mb(r.get("peak_mb")), fmt_ms(r.get("median_ms"))]
        lines.append(f"    {SHORT[key]} & " + " & ".join(cells) + " \\\\")
    lines += ["    \\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=1, help="thread budget shown in the tables")
    ap.add_argument("--cpu", default=None, help="CPU shown in the tables (default: this machine's)")
    ap.add_argument("--runs", default=str(OUT / "runs.jsonl"))
    args = ap.parse_args()
    cpu = args.cpu or common.cpu_name()

    S = summary(Path(args.runs))
    S.to_csv(OUT / "summary.csv", index=False)
    tex = []
    for n in common.TABLES:
        cost = S[(S.cpu == cpu) & (S.table == n) & (S.threads == args.threads)].set_index("method")
        try:
            acc = accuracy(n)
        except FileNotFoundError as e:
            print(f"table {n}: accuracy columns unavailable ({e.filename})")
            acc = pd.DataFrame()
        T = acc.join(cost[["peak_mb", "median_ms", "p95_ms", "reps", "max_diff", "same_decision"]], how="outer")
        T.index.name = "method"
        T.insert(0, "name", [common.NAMES.get(k, k) for k in T.index])
        T.to_csv(OUT / f"table{n}.csv")
        print(f"\nTable {n} ({cpu}, {args.threads} thread(s)):\n{T.drop(columns=['name']).round(3).to_string()}")
        tex.append(latex(n, T, cpu, args.threads))
    (OUT / "tables.tex").write_text("\n".join(tex))
    print(f"\nwrote {OUT / 'summary.csv'}, {OUT}/table3-5.csv and {OUT / 'tables.tex'}")


if __name__ == "__main__":
    main()
