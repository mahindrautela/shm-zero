#!/usr/bin/env bash
# Latency study: peak RAM and latency per decision for every method of Tables 3, 4 and 5.
# Run from anywhere; it works from the repository root:
#
#     bash latency/reproduce.sh
#     THREADS="1 4 8" PAPER_THREADS=1 bash latency/reproduce.sh
#     PY=~/miniconda3/envs/gwtsfm/bin/python PY_MOIRAI=~/miniconda3/envs/gwtsfm-moirai/bin/python bash latency/reproduce.sh
#
# CPU only: CUDA is hidden from every process (CUDA_VISIBLE_DEVICES="") and every model is
# loaded on "cpu". The two Python environments are those of the main pipeline (README.md),
# with the packages of latency/requirements.txt added.
#
# Steps 1-3 run scripts of the main pipeline (each skips what already exists), so that this
# file also works on a fresh clone. Step 5 is the measurement: run it on an otherwise idle
# machine, on mains power. Results: results/latency/ (see latency/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
PY_MOIRAI=${PY_MOIRAI:-$HOME/miniconda3/envs/gwtsfm-moirai/bin/python}
if [ ! -x "$PY_MOIRAI" ] && [ -x "$HOME/miniconda3/envs/gwtsfm-moirai/python.exe" ]; then
  PY_MOIRAI=$HOME/miniconda3/envs/gwtsfm-moirai/python.exe        # conda layout on Windows
fi
THREADS=${THREADS:-"1 8"}          # thread budgets to measure
PAPER_THREADS=${PAPER_THREADS:-1}  # the budget shown in the paper's tables
export CUDA_VISIBLE_DEVICES="" TIREX_NO_CUDA=1
SIX="chronos2 chronos_bolt tirex moment mantis ttm"

# 1. Data of Tasks 1-3 (main pipeline) ------------------------------------------------------
[ -f data/gwtcw/gwtcw.npz ] || $PY scripts/prepare_gwtcw.py
mkdir -p data/nasa
if [ ! -f data/nasa/layup2.npz ]; then
  # The NASA archive was unavailable from its public address in December 2026 (HTTP 403).
  # A copy of Composites.zip, Layup2.zip or layup2.npz placed in data/nasa/ is used as it is
  # and never deleted; without one, Table 4 is skipped.
  if [ ! -s data/nasa/Layup2.zip ] && [ ! -s data/nasa/Composites.zip ]; then
    curl -fL -o data/nasa/Composites.zip.part "https://phm-datasets.s3.amazonaws.com/NASA/2.+Composites.zip" \
      && mv data/nasa/Composites.zip.part data/nasa/Composites.zip || rm -f data/nasa/Composites.zip.part
  fi
  if [ ! -s data/nasa/Layup2.zip ] && [ -s data/nasa/Composites.zip ]; then
    unzip -p data/nasa/Composites.zip "2. Composites/Layup2.zip" > data/nasa/Layup2.zip || rm -f data/nasa/Layup2.zip
  fi
  if [ -s data/nasa/Layup2.zip ]; then
    $PY scripts/prepare_nasa.py
  else
    echo "NASA composites archive unavailable: Table 4 is skipped"
  fi
fi
[ -f data/ogw1/residuals.npz ] || { $PY scripts/fetch_ogw1.py && $PY scripts/prepare_ogw1.py; }

# 2. Embeddings used to fit the heads and references (main pipeline, as in reproduce.sh) ---
NASA=""; [ -f data/nasa/layup2.npz ] && NASA=nasa
$PY scripts/embed.py $NASA ogw1_residuals ogw1_baselines --models $SIX
$PY scripts/embed.py gwtcw --models chronos2 chronos_bolt tirex
$PY scripts/embed.py gwtcw --models moment mantis ttm --all-repeats
$PY scripts/embed.py gwtcw $NASA ogw1_residuals ogw1_baselines --models timesfm sundial --device cpu
$PY_MOIRAI scripts/embed.py gwtcw $NASA ogw1_residuals ogw1_baselines --models moirai2

# 3. Accuracy columns of Tables 3-5 (main pipeline; skipped if their results exist) -------
[ -f results/task1_gwtcw/cv_metrics.csv ] || $PY scripts/task1_gwtcw.py
[ -z "$NASA" ] || [ -f results/task2_nasa/signal_auc.csv ] || $PY scripts/task2_nasa.py
[ -f results/task3_ogw1/network_localisation.csv ] || $PY scripts/task3_ogw1_network.py

# 4. References, heads and test scans fixed in advance (untimed) ---------------------------
$PY latency/prepare.py

# 5. The measurements: every method x thread budget, memory and latency, one process each --
$PY latency/benchmark.py --threads $THREADS --py-moirai "$PY_MOIRAI"

# 6. Tables 3-5 with the columns peak RAM and latency per decision -------------------------
$PY latency/tables.py --threads "$PAPER_THREADS"
