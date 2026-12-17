# gwshm-tsfm

Frozen time series foundation models on guided-wave structural health monitoring data. Nine pretrained
models embed each ultrasonic signal (their weights never change), and light heads or distance scores
are computed on the embeddings for three tasks: damage classification (GW-TCW), delamination detection
(NASA PCoE composites), and damage localisation (Open Guided Waves), the last one also under
temperature change.

This file explains how to run the scripts and reproduce the results.

## Repository layout

```
gwtsfm/          shared code: model wrappers (embed.py), heads, references, OGW geometry, splits
scripts/         one script per step, run from the repository root (listed below in run order)
reproduce.sh     runs every step in order
paper_results/   reference copies of the result tables, to compare a rerun against
requirements.txt pinned package versions (main environment)
data/            downloads, prepared arrays and embeddings (created by the scripts, not in git)
results/         result tables of a run (created by the scripts, not in git)
paper/           LaTeX source of the paper (optional; nothing else depends on it)
```

## Setup

Python 3.12 with conda-forge. Two environments are needed, because Moirai 2's `uni2ts` package pins
older versions of torch and numpy:

```bash
# main environment: every model except Moirai 2, and every analysis script
conda create -n gwtsfm --override-channels -c conda-forge python=3.12
conda activate gwtsfm
pip install -r requirements.txt
pip install --no-deps momentfm==0.1.4          # MOMENT (its own pins clash with the above)

# Moirai 2 environment: used only to embed with Moirai 2
conda create -n gwtsfm-moirai --override-channels -c conda-forge python=3.12
~/miniconda3/envs/gwtsfm-moirai/bin/pip install uni2ts==2.0.0
```

The largest downloads are the NASA composites archive (4.6 GB) and about 13.5 GB of range reads from
the OGW temperature archives (only the 40 kHz files are kept).

## Reproduce everything

```bash
bash reproduce.sh                       # everything on the CPU
DEVICE=mps PY_MOIRAI=~/miniconda3/envs/gwtsfm-moirai/bin/python bash reproduce.sh   # Apple GPU
```

`reproduce.sh` runs the steps below in order and ends by comparing your results with
`paper_results/`. Downloads and embeddings that already exist are skipped, so it can be stopped and
restarted. `PY` and `PY_MOIRAI` set the two Python interpreters; `DEVICE` (`cpu` or `mps`) is where
TimesFM 2.5, Sundial and the temperature-experiment embeddings run.

Time: on an Apple M3 Ultra with `DEVICE=mps` the embeddings take about three hours (most of it TiRex on
the temperature data) and the analysis scripts under an hour. On the CPU everything works, but the
temperature experiments alone take about a day.

## The steps one by one

Every script runs with default paths from the repository root, e.g. `python scripts/task2_nasa.py`,
and `--help` describes its options. The docstring at the top of each script explains what it does.

**1. Data** (writes `data/`)

| Script | What it does | Writes |
|---|---|---|
| `prepare_gwtcw.py` | downloads GW-TCW from Hugging Face | `data/gwtcw/gwtcw.npz` |
| `prepare_nasa.py` | selects the NASA layup-2 measurements (download and unzip as in `reproduce.sh`) | `data/nasa/layup2.npz` |
| `fetch_ogw1.py` | downloads OGW dataset 1 at 40, 60 and 80 kHz | `data/ogw1/ogw1_f*kHz.npz` |
| `prepare_ogw1.py` | damage residuals and healthy drift residuals | `data/ogw1/residuals.npz` |
| `fetch_ogw_temperature.py` | downloads the OGW temperature dataset at 40 kHz (range reads) | `data/ogw_temp/ogwT_*.npz` |
| `task3_temperature_prepare.py` | checks that it is the OGW-1 plate; temperature-compensated residuals | `data/ogw_temp/task3t_inputs.npz` |

**2. Embeddings** (the slow step; writes `data/embeddings/`)

| Script | What it does |
|---|---|
| `embed.py` | embeds the signals of Tasks 1–3 with each model (`--models`, `--device`) |
| `task3_temperature_embed.py` | embeds the compensated residuals of the temperature experiment |
| `count_parameters.py` | size and embedding dimension of each model → `results/models/models.csv` |

Run Moirai 2 with the second environment, e.g.
`~/miniconda3/envs/gwtsfm-moirai/bin/python scripts/embed.py --models moirai2`.

**3. The tasks** (writes `results/`)

| Script | What it does | Writes |
|---|---|---|
| `task1_gwtcw.py` | Task 1: classification with grouped cross-validation, label efficiency, leaky split | `results/task1_gwtcw/` |
| `task1_cnn_check.py` | Task 1: is the 1D-CNN's gap leakage or under-training? | printed |
| `task2_nasa.py` | Task 2: detection within and across specimens, damage growth | `results/task2_nasa/` |
| `task3_ogw1_paths.py` | Task 3: damage zone from one path at a time | `results/task3_ogw1/metrics.csv` |
| `task3_ogw1_network.py` | Task 3: damage zone from the 36-path damage-index map | `results/task3_ogw1/` |
| `task3_temperature.py` | Task 3 under temperature change | `results/task3_temperature/` |

`task3_temperature.py` needs the maps written by `task3_ogw1_network.py`, so run that first.

**4. Extended experiments E1–E5** (the `ext_` scripts; writes `results/ext_*/`)

| Scripts | Experiment |
|---|---|
| `check_mps.py` | embeddings on the Apple GPU against the CPU (run before using `--device mps`) |
| `ext_temperature_embed.py`, `ext_temperature.py` | E1: damage detection under temperature change |
| `ext_pooling_embed.py`, `ext_pooling.py` | E2: read-outs (mean, max, last token) and layers |
| `ext_nasa_prepare.py`, `ext_nasa_embed.py`, `ext_nasa.py` | E3: other NASA layups and boundary conditions |
| `ext_stats.py` | E4: confidence intervals and paired tests for Tasks 1–3 |
| `ext_task3.py` | E5: Task 3 coordinates, unseen zones, missing sensors |

Run each `*_embed.py` / `*_prepare.py` before its analysis script; `ext_stats.py` and `ext_task3.py` use
the results of step 3.

**5. Checks**

| Script | What it does |
|---|---|
| `audit_datasets.py` | dataset audits (repeated acquisitions, sign-inverted signals, energy near and far from damage) → `paper_results/audits.json` |
| `compare_results.py` | compares every table in `results/` with the committed copy in `paper_results/` |

## Checking your results

```bash
python scripts/compare_results.py            # per file: rows matched, values that differ, largest difference
python scripts/compare_results.py --rows 5   # also list the five largest differences
```

The reference tables were computed on two machines: the six original models (Chronos-2, Chronos-Bolt,
TiRex, MOMENT, Mantis, TTM) and the trained references on an x86 CPU, where a rerun reproduces them
exactly; TimesFM 2.5, Sundial and Moirai 2 on an Apple M3 Ultra (TimesFM and Sundial on its GPU). On
other hardware a few values move slightly, up to about 0.06 for TiRex and the 1D-CNN, whose long
recurrence and training are not bit-reproducible across CPU architectures.
`scripts/keep_published_rows.py` puts the reference rows of the six original models and the trained
references back into `results/` (`--check` only reports the differences).

To update the reference copies after a deliberate change, run `python scripts/export_results.py`
(copies the result tables from `results/` into `paper_results/`) and commit them.

## Devices

Every model runs on the CPU by default. `--device mps` runs a model on an Apple GPU; this was checked
against the CPU by `check_mps.py` for TimesFM 2.5 and Sundial, which were embedded on the GPU. Mantis
gives wrong embeddings on MPS and is refused there; Moirai 2 runs on the CPU only. Only one model may
run on MPS per process (torch can reuse an attention kernel from an earlier model), so the scripts
start one process per model by themselves.
