"""Paths, model names and the random seed shared by every script."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"            # downloaded data, prepared arrays and embeddings (not in git)
RESULTS = ROOT / "results"      # outputs of the three task scripts (not in git)
EMBEDDINGS = DATA / "embeddings"

SEED = 0                        # every random choice in the project starts from this seed

# Model key (used in file names and on the command line) -> name shown in result tables.
# The nine frozen models of the paper. The first six are those of the original study;
# TimesFM 2.5, Sundial and Moirai 2 were added in the second round (ADDED_MODELS).
PAPER_MODELS = {
    "chronos2": "Chronos-2",
    "chronos_bolt": "Chronos-Bolt (base)",
    "tirex": "TiRex",
    "moment": "MOMENT-1 (base)",
    "mantis": "Mantis-8M",
    "ttm": "TTM-R2",
    "timesfm": "TimesFM 2.5",
    "sundial": "Sundial (base)",
    "moirai2": "Moirai 2.0 (small)",
}

# The models added after the original six. One result depends on the order of the feature
# sets: Task 1's label-efficiency subsets are drawn from one random stream, method after
# method. These three are scored after the raw-signal and |FFT| references, so that every
# earlier method keeps the draws of the original study.
ADDED_MODELS = ("timesfm", "sundial", "moirai2")

# Every model with an Embedder in gwtsfm.embed (the same nine).
MODELS = dict(PAPER_MODELS)
