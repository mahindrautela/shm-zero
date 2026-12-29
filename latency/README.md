# Latency study: peak RAM and latency per decision

This folder measures what each method of the paper's three main result tables costs on a
CPU: the **peak RAM** of the process during a decision and the **latency per decision**.
These are the two columns added to Tables 3, 4 and 5. It reuses the main pipeline
(`gwtsfm/` and `scripts/`) for everything except the measurement itself, and changes
nothing outside this folder.

```bash
bash latency/reproduce.sh                       # from a fresh clone: data, embeddings, results, measurements
THREADS="1 4 8" bash latency/reproduce.sh       # measure more thread budgets
```

## What a decision is

A decision starts when a complete scan, as recorded, is in memory. It ends when the method
returns its output. In between come input preparation, feature extraction and the task
computation. The healthy references and the fitted heads are prepared in advance and are
not timed (the definition in the paper's appendix, "What remains to be measured on CPUs?").

| Table | Task | One decision | Signals | Output |
|---|---|---|---|---|
| 3 | classification, GW-TCW | one signal (1,000 samples at 2 MHz) | 1, embedded as x and −x | P(damaged) |
| 4 | detection, NASA | one measurement (36 paths × 7 frequencies, 2,000 samples at 1.2 MHz) | 252 | damage score |
| 5 | localisation, OGW-1 | one damage case at 40, 60 and 80 kHz (66 pairs at 10 MHz each) | 108 | damage zone |

What is timed, per table:
- **Table 3:** scaling, then the embedding of x and −x and the logistic head. For the
  references: \|FFT\| and its head; the MiniRocket transform and ridge; the 1D-CNN.
- **Table 4:** cropping to 1,024 samples and scaling, then the embedding (MOMENT and Mantis:
  two 512-sample windows), the same-path distance to the healthy reference and the mean
  over the 252 signals. Residual energy and 1 − ρ are computed on the raw signals.
- **Table 5:** choosing the 36 crossing paths, decimating from 10 MHz to 1 MHz, the
  512-sample window from the onset, and subtracting the phase's baseline mean. Then the
  embedding, the damage index of each path against the drift statistics, the 108-value
  log-DI map and the zone classifier. Residual energy skips the embedding.

Each method keeps the batching of the main pipeline: 64 signals per forward pass.

## How it is measured

- **One process per configuration** (table × method × thread budget × pass). No model or
  measurement disturbs another. Moirai 2 runs in its own environment, as in the main pipeline.
- **CPU only.** CUDA is hidden (`CUDA_VISIBLE_DEVICES=""`) and every model is loaded on
  `cpu`. Each run records `cuda_available` (always false) and the thread count torch used.
- **Thread budget.** Every thread pool is set to the budget: torch, OpenMP/MKL/OpenBLAS, and
  numba for MiniRocket. The process is pinned to that many distinct performance cores (one
  logical CPU per core) on Windows and Linux. macOS has no pinning interface.
- **Peak RAM (memory pass).** This is the resident memory of the whole process: Python,
  libraries, model weights, references and the scan. That is what a device must provide. A
  thread samples it every millisecond during three decisions, and the operating system's
  peak counter catches any spike between samples. Memory after start-up and after loading
  is stored too.
- **Latency (latency pass, separate process).** Two warm-up decisions, then 20 timed
  decisions cycling over the test scans. A slow configuration stops after 300 s once five
  decisions are done. Median, 95th percentile and the time per stage (preparation,
  embedding, head) are stored.
- **Correctness.** Every timed decision is compared with the output of the main pipeline
  for the same scan (`max_diff`, `same_decision`). `prepare.py` stops if a stored
  reference or head does not reproduce the pipeline's values.

## Files

| File | What it does |
|---|---|
| `reproduce.sh` | runs the steps below; the data, embeddings and accuracy results come from the main pipeline's scripts |
| `prepare.py` | fixes references, heads and test scans with the pipeline's code (untimed) → `data/latency/` |
| `worker.py` | one configuration in one process: memory or latency pass → one line of `results/latency/runs.jsonl` |
| `benchmark.py` | runs every configuration not yet measured on this CPU (restartable) |
| `tables.py` | Tables 3–5 with the two new columns → `results/latency/table3.csv` … and `tables.tex` |
| `common.py` | paths, the methods of each table, thread budget and pinning, memory sampling, platform description |
| `requirements.txt` | the package added to each environment |

Test data, fold 0 of each task's cross-validation:
- **Table 3:** 8 healthy and 8 damaged held-out signals.
- **Table 4:** 8 measurements of the specimen held out in the cross-specimen setting, among
  them the 20,000-cycle one.
- **Table 5:** the 7 held-out positions D1, D5, …, D25. Their 10 MHz files are downloaded by
  `prepare.py`.

## Other CPUs

The measurement needs the main environments, `data/latency/` (about 100 MB) and this
folder. It does not need the datasets or the embeddings:
1. Copy `data/latency/` to the other machine.
2. Run `python latency/benchmark.py` there.
3. Run `python latency/tables.py --cpu "<that CPU>"` on either machine, with the runs from
   both machines in `results/latency/runs.jsonl`.

Every run stores the CPU, OS, Python, numpy and torch versions, and whether the machine was
on mains power.

## Notes

- Laptops: measure on mains power with nothing else running. The runs record the power state.
- Peak RAM counts every resident page of the process, shared library pages included. It
  therefore depends on the OS and the library builds. Compare methods on one platform.
- Moirai 2 runs with torch 2.4 (its own environment); the other models run with torch 2.11.
- `max_diff` compares each decision with the pipeline's output for the same scan. It is at
  most 1e-4 for every method except TiRex on Table 3: 0.002 in probability with 1 thread,
  0.014 with 8. On the CPU, TiRex's embedding of a signal changes by about 0.1% with the
  other signals in its batch (the pipeline embeds 64 signals at a time, a decision 2), and
  slightly with the number of threads. The decisions are the same (`same_decision` = 1).
- TiRex pads every input to its training context (`_prepare_context_for_embedding` in the
  `tirex` package), and without CUDA it runs its sLSTM cells in plain PyTorch, one patch
  after another (`sLSTMCellTorch.slstm_forward`). Its cost per signal therefore barely
  depends on the signal's length, 8 threads speed it up only 1.1-1.3 times, and on the CPU
  it is far slower than its size suggests.
- NASA's public address for the composites archive returned HTTP 403 in December 2026.
  A copy of `Composites.zip`, `Layup2.zip` or `layup2.npz` placed in `data/nasa/` is used
  (and never deleted); without one, Table 4 is skipped.
