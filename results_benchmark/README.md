# Reported measurements

The files in this directory, in `results_selection/` and in
`results_diagnostics/` are the output of the runs quoted in the paper. They are
committed on purpose: the manuscript states that the raw measurements are
deposited with the code, and this is where they are.

## This directory: Components A and B

| file | content |
|---|---|
| `componentA.csv` | per-dataset training time, prediction time, model bytes, peak RSS and accuracy, for the dense k-PGM, the k-PGM from explicit features and the Rc-PGM, at the copy numbers of Table 7 (Table 8) |
| `componentA_meta.json` | environment of the run, the file the copy numbers were read from, per-dataset thresholds with the rank retained by the fit (`rank`, the `r_{G^c}` of Table 7), argmax agreement of the equivalence check (`argmax_agreement`: dense k-PGM and Rc-PGM; `argmax_agreement_features`: dense k-PGM and k-PGM from explicit features) |
| `componentB/<dataset>/componentB.csv` | the same quantities along the sweep over `N`, for the three realizations, at the copy numbers of `config.SWEEPS`: Skin Segmentation (`c = 2 … 7`, `N = 25 … 8000`), MAGIC Gamma Telescope (`c = 2, 3, 4`), Pendigits and Letter Recognition (`c = 2, 3`), the last three up to `N = 16000` or the samples available |
| `componentB/<dataset>/componentB_meta.json` | environment, number of features and classes, the copy numbers, the thresholds of each `c` at the largest `N` with the rank retained there, the rank at every `N`, the sweep grid, the pool of training samples and the test-set size |
| `componentB/<dataset>/componentB_crossovers.csv` | for each `c` and quantity, the threshold, the empirical crossover of the dense k-PGM and the Rc-PGM, and their ratio; for the training memory, also the threshold of the per-class peak (`theoretical_class`) |
| `componentB/<dataset>/componentB_crossovers_dense_features.csv` | the same for the dense k-PGM and the k-PGM from explicit features |
| `componentB/<dataset>/componentB_crossovers_features.csv` | the empirical crossover of the k-PGM from explicit features and the Rc-PGM, which has no threshold |
| `componentB/<dataset>/componentB_crossover_c{c}.png`, `.pdf` | one figure per copy number, as written by the harness |
| `componentB/<dataset>/componentB_crossover_all.png`, `.pdf` | every copy number on one page, drawn from `componentB.csv` by `pgm bench replot --combined` (the figures of the appendix of the paper) |
| `componentB/componentB_summary.csv` | the three tables of every dataset in one file |

The sizes of a sweep are those of the grid up to rounding: each class gets its
share of `N`, rounded and at least one, so on Pendigits and Letter Recognition
a size may differ from the grid point by a few samples. The size actually used
is the one recorded.

## The other two directories

| file | content |
|---|---|
| `results_selection/selection_sweep.csv` | every dataset at every `c = 1 … 9`: mean, standard deviation and standard error of the cross-validated accuracy, test accuracy, `d_sym`, `r_{G^c}`, thresholds and the three advantage flags |
| `results_selection/selection.csv` | the selected row of each dataset (Table 7) |
| `results_selection/selection_meta.json` | the protocol: split seed, folds, repetitions, rule, environment |
| `results_selection/tables.tex` | the LaTeX rows of Table 7 and of the two appendix tables, from `pgm paper tables` |
| `results_diagnostics/povm.csv` | completeness and positivity residuals of the truncated measurement, retained rank and discarded eigenvalues, for every dataset at every `c = 1 … 9` |
| `results_diagnostics/povm_meta.json` | environment and protocol of that run |

## Provenance

Components A and B were run on 2026-12-14 and 2026-12-15 by the code at tag
`v1.2.0-rc1` (commit `d63f6f4`), on the machine described in
`docs/environment.md`, in the locked environment, with one BLAS thread and the
truncation threshold `BASE_TOL = 1e-10` on the spectrum of `σ`:

```bash
pgm bench b --reps 3
pgm bench a --reps 5 --mem-limit-gb 500
```

Component B was run one dataset at a time (`--sweep-datasets`); the
summary is rebuilt from every dataset directory present, so it is the same as
that of a single invocation. No configuration was skipped.

After these runs, the count of the training memory of the Rc-PGM with all
densities formed at once was extended to the reduced vectors they are formed
from. That changes one threshold, `tr_mem_thr`, and nothing that was measured.
It was recomputed with the new code in `componentA_meta.json` and in every
`componentB_meta.json`, and with it the threshold and the ratio of the
training memory in `componentB_crossovers.csv` and in the summary; every other
threshold of Component B is reproduced by the code as it is. `tests/test_deposited_results.py`
recomputes all of them, and every crossover table, from the files.

In `componentA_meta.json`, the thresholds of prediction time and stored model
and the per-class training-memory threshold were computed by `v1.2.0-rc1`
with the largest possible rank, `min(N, d_sym)`, and with the largest class
taken as the whole training set. They were recomputed with the rank retained
by the fit, which is that of Table 7, and with the fraction of the largest
class, as Component B does; no measurement changes.

The release `v1.2.0` differs from `v1.2.0-rc1` in the thresholds above, which
Component A now computes after the fit, and in the processing of the results:
`pgm paper numbers` also prints the estimate described at the end of this
note. The estimators and the code that measures them are those that took the
measurements.

`results_selection/` and `results_diagnostics/` were produced on 2026-11-04 by
the code at tag `v1.1.0-rc1` (commit
`881e4c597f6d121202363ae0dbfd4611b4f21952`), in the same environment:

```bash
pgm diag povm --mem-limit-gb 500
pgm select
pgm paper tables > results_selection/tables.tex
```

Run again from `v1.2.0-rc1`, they give the same files, apart from the
environment recorded in the `*_meta.json`. The threshold `tr_mem_thr` in
`selection.csv` and `selection_sweep.csv` was recomputed in the same way as
above; no advantage flag changes.

The runs of v1.1.0 (Component B on Skin Segmentation only, Component A without
the k-PGM from explicit features) are reproducible from tag `v1.1.0` and from
its Zenodo archive; those of v1.0.x (threshold `1e-6` on the spectrum of `G^c`,
copy numbers chosen on the test set) from tag `v1.0.1`.

## Regenerating them

```bash
pgm data fetch            # once, if datasets/ is empty
pgm diag povm --mem-limit-gb 500
pgm select
pgm paper tables > results_selection/tables.tex
pgm bench b --reps 3
pgm bench a --reps 5 --mem-limit-gb 500
pgm paper numbers         # every figure quoted in the paper
```

The commands write into these directories, so a re-run overwrites the
deposited files in place; `git status` is the safety net, and `--outdir` writes
a run elsewhere.

Timings and peak memory depend on the machine; the equivalence check, the copy
numbers, the cross-validated and test accuracies, the retained ranks
`r_{G^c}`, the residuals and the model sizes do not, and should reproduce
exactly. The peak RSS is a delta over each phase, so at small sizes it is
dominated by memory the allocator reuses within the process; at large sizes it
follows `4 N² · 8` bytes for the dense k-PGM and `max_j #k_j · d_sym² · 8` bytes
for the Rc-PGM.

Besides the crossovers, `pgm paper numbers` prints for every dataset an
estimate of the training-time crossover of the dense k-PGM and the k-PGM from
explicit features with the part of the latter's fit that does not depend on
`N` set aside. That part is taken as the excess of its training time over that
of the dense k-PGM at the smallest `N`; the result is an estimate, not a
measurement, and at small `d_sym` it falls before the grid.
