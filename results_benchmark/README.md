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
| `componentB/<dataset>/componentB_crossovers.csv` | for each `c` and quantity, the threshold, the empirical crossover of the dense k-PGM and the Rc-PGM, and their ratio; for the training memory, also the threshold of the peak of the implementation (`theoretical_impl`) |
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

Every file in this directory, in `results_selection/` and in
`results_diagnostics/` was produced on 2026-12-19 and 2026-12-20 by the code at
tag `v1.2.1-rc1` (commit `1509a2f`), on the machine described in
`docs/environment.md`, in the locked environment, with one BLAS thread and the
truncation threshold `BASE_TOL = 1e-10` on the spectrum of `σ`, by one run in
this order:

```bash
pgm diag povm --mem-limit-gb 500
pgm select
pgm paper tables > results_selection/tables.tex
pgm bench b --reps 3 --sweep-datasets <dataset>   # skin, pendigits, letter, magic
pgm bench a --reps 5 --mem-limit-gb 500
```

Component B was run one dataset at a time; the summary is rebuilt from every
dataset directory present, so it is the same as that of a single invocation.
No configuration was skipped. The combined figures were drawn afterwards from
`componentB.csv` by `pgm bench replot --combined`.

`v1.2.1-rc1` differs from the code of the earlier runs (`v1.2.0-rc1`) in the
fit of the Rc-PGM, which forms the sum of the densities of a class as one
matrix product instead of holding the density of every sample. The
classifier is the same. Against the runs of `v1.2.0-rc1`: `selection.csv`,
`selection_sweep.csv` and `tables.tex` are identical; in `povm.csv` the
retained ranks and the counts are identical and the residuals differ only in
rounding; in Components A and B the accuracies are identical, the timings of
the dense k-PGM and of the k-PGM from explicit features agree within a few
per cent, and the training time and peak memory of the Rc-PGM are lower. The
training-memory threshold of the implementation is `tr_mem_thr_impl`; the
per-class threshold of the earlier runs no longer describes the code.
`tests/test_deposited_results.py` recomputes every threshold and every
crossover table from the files.

The release `v1.2.1` differs from `v1.2.1-rc1`, which took these
measurements, in the c-PGM, which forms the sum of the densities of a class
as one matrix product and scores a test sample as a quadratic form (the
c-PGM is not measured here), in its version number and in the documentation
of the runs.

The runs of v1.2.0 and earlier are reproducible from their tags and Zenodo
archives: `v1.2.0` (Rc-PGM forming the densities one by one), `v1.1.0`
(Component B on Skin Segmentation only, Component A without the k-PGM from
explicit features), `v1.0.1` (threshold `1e-6` on the spectrum of `G^c`, copy
numbers chosen on the test set).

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
dominated by memory the allocator reuses within the process, and for the
Rc-PGM it is often below the resolution of the measurement and recorded as 0.
At large sizes it follows `4 N² · 8` bytes for the dense k-PGM; for the Rc-PGM
it is of the order of `(N d_sym + l d_sym²) · 8` bytes, and where it is
resolved it lies between 1.5 and 3.2 times that count, the rest being the
eigenvectors, projectors and operators held at the same time.

Besides the crossovers, `pgm paper numbers` prints for every dataset an
estimate of the training-time crossover of the dense k-PGM and the k-PGM from
explicit features with the part of the latter's fit that does not depend on
`N` set aside. That part is taken as the excess of its training time over that
of the dense k-PGM at the smallest `N`; the result is an estimate, not a
measurement, and at small `d_sym` it falls before the grid.
