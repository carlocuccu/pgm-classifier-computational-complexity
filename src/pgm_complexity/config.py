"""Constants of the measurement protocol.

Every number here is one the manuscript quotes or the harness records, kept in
one place so that a run and its metadata cannot disagree about them.
"""

from __future__ import annotations

# Eigenvalue threshold of the pseudo-inverse square root. All three estimators
# truncate the spectrum of sigma = sum_j p_j rho_j, a density operator of trace
# one (the k-PGM through K = W^{1/2} G^c W^{1/2}, which has the same nonzero
# spectrum), and all three use the same threshold, independent of N. Its value
# is a margin above the rounding noise of a double-precision eigensolver,
# about d_sym * eps * lambda_max <~ 1e-12 for d_sym up to a few thousand.
# It is recorded in every *_meta.json.
#
# Up to v1.0.1 the threshold was 1e-6 on the spectrum of the unweighted G^c,
# i.e. 1e-6 / N on sigma; the runs of that version are reproducible from its
# tag.
BASE_TOL = 1e-10

# The eleven datasets of Table 7. Their copy numbers are not fixed here: they
# are chosen by `pgm select` (cross-validation on the training set) and read
# by Component A from results_selection/selection.csv.
DATASETS = (
    "analcatdata_dmft",
    "balance-scale",
    "car",
    "cleveland-nominal",
    "cloud",
    "confidence",
    "ecoli",
    "haberman",
    "iris",
    "led7",
    "new-thyroid",
)
# Default Component A selection: the six datasets of Table 8.
DEFAULT_A = ["balance-scale", "haberman", "iris", "led7", "ecoli", "car"]

SKIN_FILE = "Skin_NonSkin.txt"

# Component B sweeps N, at several copy numbers, on every dataset of SWEEPS.
# The grid of a dataset is BASE_SWEEP cut at its largest N: ``nmax`` when
# given, else the samples left after the test set, capped at SWEEP_CAP (see
# `sweep.sweep_grid`). The copy numbers are those whose training-time
# threshold falls inside that grid (`pgm bench plan` prints where every
# threshold falls). d_enc = d_raw + 1:
#   skin       d_raw =  3, l =  2: d_sym = 10, 20, 35, 56, 84, 120 (c = 2 ... 7)
#   magic      d_raw = 10, l =  2: d_sym = 66, 286, 1001            (c = 2 ... 4)
#   pendigits  d_raw = 16, l = 10: d_sym = 153, 969                 (c = 2, 3)
#   letter     d_raw = 16, l = 26: d_sym = 153, 969                 (c = 2, 3)
# Skin keeps the grid of the earlier runs, up to N = 8000.
SWEEPS = {
    "skin": {"copies": [2, 3, 4, 5, 6, 7], "nmax": 8000},
    "magic": {"copies": [2, 3, 4], "nmax": None},
    "pendigits": {"copies": [2, 3], "nmax": None},
    "letter": {"copies": [2, 3], "nmax": None},
}
SKIN_COPIES = SWEEPS["skin"]["copies"]
# The test set of every sweep, drawn once, stratified, before the grid.
SWEEP_TEST = 2000
SWEEP_CAP = 16000
# From N = 25, so that the thresholds of the smallest copy numbers (about 15
# at c = 2 on Skin) fall inside the sweep.
BASE_SWEEP = [25, 50, 100, 250, 500, 1000, 1750, 3000, 5000, 8000, 12000, 16000]
