#!/usr/bin/env bash
# Reproduce every result, from the public data to the result tables in results/.
# Run from the repository root:
#
#     bash reproduce.sh                                   # everything on the CPU
#     DEVICE=mps PY_MOIRAI=~/miniconda3/envs/gwtsfm-moirai/bin/python bash reproduce.sh
#
# Two Python environments are needed (see README.md): the main one (PY) and one for Moirai 2
# (PY_MOIRAI), because Moirai's uni2ts package pins older torch and numpy versions.
# Downloads and embeddings that already exist are skipped, so the script can be restarted.
#
# DEVICE is where TimesFM 2.5, Sundial and the temperature embeddings run: "cpu" (default) or
# "mps" (Apple GPU, checked against the CPU by scripts/check_mps.py). On the CPU every step works,
# but the temperature experiments take about a day, mostly TiRex.
#
# The last step compares your results with the reference tables committed in paper_results/.
set -euo pipefail
PY=${PY:-python}
PY_MOIRAI=${PY_MOIRAI:-$HOME/miniconda3/envs/gwtsfm-moirai/bin/python}
DEVICE=${DEVICE:-cpu}
SIX="chronos2 chronos_bolt tirex moment mantis ttm"     # the six models that always run on the CPU

# 1. Data --------------------------------------------------------------------------------------
$PY scripts/prepare_gwtcw.py                       # Task 1: GW-TCW from Hugging Face

mkdir -p data/nasa                                 # Task 2: NASA PCoE composites (4.6 GB download)
if [ ! -f data/nasa/layup2.npz ]; then
  [ -f data/nasa/Layup2.zip ] || {
    [ -f data/nasa/Composites.zip ] || \
      curl -L -o data/nasa/Composites.zip "https://phm-datasets.s3.amazonaws.com/NASA/2.+Composites.zip"
    unzip -p data/nasa/Composites.zip "2. Composites/Layup2.zip" > data/nasa/Layup2.zip; }
  $PY scripts/prepare_nasa.py
fi

$PY scripts/fetch_ogw1.py                          # Task 3: OGW dataset 1 at 40, 60 and 80 kHz
$PY scripts/prepare_ogw1.py                        # damage and drift residuals
$PY scripts/fetch_ogw_temperature.py --freq 40     # Task 3 under temperature (~13.5 GB read)
$PY scripts/task3_temperature_prepare.py           # identity checks, compensated residuals

# 2. Frozen embeddings (the slow step) -----------------------------------------------------------
$PY scripts/embed.py nasa ogw1_residuals ogw1_baselines --models $SIX
$PY scripts/embed.py gwtcw --models chronos2 chronos_bolt tirex
$PY scripts/embed.py gwtcw --models moment mantis ttm --all-repeats   # also used by the leaky-split check
$PY scripts/embed.py --models timesfm sundial --device $DEVICE
$PY_MOIRAI scripts/embed.py --models moirai2
$PY scripts/task3_temperature_embed.py --device $DEVICE   # Mantis runs on the CPU whatever the device
$PY_MOIRAI scripts/task3_temperature_embed.py --models moirai2
$PY scripts/count_parameters.py                    # size and embedding dimension of each model
$PY_MOIRAI scripts/count_parameters.py --models moirai2

# 3. The three tasks, and Task 3 under temperature ------------------------------------------------
$PY scripts/task1_gwtcw.py
$PY scripts/task1_cnn_check.py
$PY scripts/task2_nasa.py
$PY scripts/task3_ogw1_paths.py
$PY scripts/task3_ogw1_network.py
$PY scripts/task3_temperature.py

# 4. Extended experiments E1-E5 (the ext_ scripts) ---------------------------------------------
if [ "$DEVICE" = "mps" ]; then $PY scripts/check_mps.py; fi
$PY scripts/ext_temperature_embed.py --device $DEVICE
$PY_MOIRAI scripts/ext_temperature_embed.py --models moirai2
$PY scripts/ext_temperature.py                     # E1 detection under temperature change
$PY scripts/ext_pooling_embed.py --device $DEVICE
$PY_MOIRAI scripts/ext_pooling_embed.py --models moirai2
$PY scripts/ext_pooling.py                         # E2 read-outs and layers
$PY scripts/ext_nasa_prepare.py
$PY scripts/ext_nasa_embed.py --device $DEVICE
$PY_MOIRAI scripts/ext_nasa_embed.py --models moirai2
$PY scripts/ext_nasa.py                            # E3 other NASA layups and boundary conditions
$PY scripts/ext_stats.py                           # E4 confidence intervals and paired tests
$PY scripts/ext_task3.py                           # E5 Task 3: coordinates, unseen zones, missing sensors

# 5. Dataset audits, and a comparison with the committed reference results ---------------------
$PY scripts/audit_datasets.py
$PY scripts/compare_results.py
