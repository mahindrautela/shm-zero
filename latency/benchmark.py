"""Run every configuration of the latency study, each in its own process (worker.py).

For each table (3, 4, 5), method, thread budget and pass (memory, latency), start
worker.py with the right interpreter (Moirai 2 needs the gwtsfm-moirai environment), with
CUDA hidden, the thread pools set to the budget and the process pinned to distinct
performance cores. Results are appended to results/latency/runs.jsonl, one JSON line per
run, and a configuration already measured on this machine is skipped, so the study can be
stopped and restarted. A failed run is logged and the others go on.

Only one run at a time, and nothing else should run on the machine meanwhile: the
timings are only as clean as the machine is idle.

    python latency/benchmark.py                               # everything, 1 and 8 threads
    python latency/benchmark.py --tables 3 --methods ttm mantis --threads 1
    python latency/benchmark.py --py-moirai ~/miniconda3/envs/gwtsfm-moirai/bin/python
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import BUNDLE, OUT, TABLES  # noqa: E402

WORKER = Path(__file__).resolve().parent / "worker.py"


def default_moirai_python() -> str:
    """The gwtsfm-moirai interpreter in the usual conda location (Windows or Unix layout)."""
    base = Path.home() / "miniconda3" / "envs" / "gwtsfm-moirai"
    win = base / "python.exe"
    return str(win if win.exists() else base / "bin" / "python")


def done_runs(path: Path, cpu: str) -> set:
    """Configurations already measured on this CPU: (table, method, threads, pass)."""
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("cpu") == cpu:
                done.add((r["table"], r["method"], r["threads"], r["pass"]))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=int, nargs="+", default=list(TABLES), choices=list(TABLES))
    ap.add_argument("--methods", nargs="*", default=None, help="only these methods (default: all)")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--passes", nargs="+", default=["memory", "latency"], choices=["memory", "latency"])
    ap.add_argument("--py", default=sys.executable, help="interpreter of the main environment")
    ap.add_argument("--py-moirai", default=default_moirai_python(), help="interpreter of gwtsfm-moirai")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--min-reps", type=int, default=5)
    ap.add_argument("--max-seconds", type=float, default=300.0)
    ap.add_argument("--no-pin", action="store_true", help="leave the cores to the scheduler")
    ap.add_argument("--out", default=str(OUT / "runs.jsonl"))
    args = ap.parse_args()

    out = Path(args.out)
    logs = out.parent / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BUNDLE / "manifest.json").read_text())
    cpu = common.cpu_name()
    done = done_runs(out, cpu)
    print(f"{cpu}: pinning {common.performance_cpus() if not args.no_pin else 'off'}", flush=True)

    todo = []
    for threads in args.threads:
        for n in args.tables:
            ready = set(manifest.get(f"table{n}", []))
            for method in TABLES[n]["methods"]:
                if args.methods and method not in args.methods:
                    continue
                if method not in ready:
                    print(f"[skip] table {n} {method}: not prepared (latency/prepare.py)", flush=True)
                    continue
                for p in args.passes:
                    if (n, method, threads, p) not in done:
                        todo.append((n, method, threads, p))
    print(f"{len(todo)} runs to do", flush=True)

    for i, (n, method, threads, p) in enumerate(todo, 1):
        py = args.py_moirai if method == "moirai2" else args.py
        cmd = [py, str(WORKER), "--table", str(n), "--method", method, "--threads", str(threads),
               "--pass", p, "--reps", str(args.reps), "--min-reps", str(args.min_reps),
               "--max-seconds", str(args.max_seconds), "--out", str(out)]
        cpus = None if args.no_pin else common.pick_cpus(threads)
        if cpus:
            cmd += ["--cpus", *map(str, cpus)]
        log = logs / f"table{n}_{method}_{threads}t_{p}.log"
        t0 = time.time()
        with open(log, "w") as fh:
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=common.cpu_only_env(threads),
                               cwd=common.ROOT)
        status = "ok" if r.returncode == 0 else f"FAILED (exit {r.returncode}, see {log})"
        last = log.read_text().strip().splitlines()[-1:] if r.returncode == 0 else []
        print(f"[{i}/{len(todo)}] table {n} {method} {threads}t {p}: {status} in {time.time() - t0:.0f}s "
              f"{last[0] if last else ''}", flush=True)


if __name__ == "__main__":
    main()
