# Reported measurements

The files in this directory, in `results_selection/` and in
`results_diagnostics/` are the output of the runs quoted in the paper. They are
committed on purpose: the manuscript states that the raw measurements are
deposited with the code, and this is where they are.

## This directory: Components A and B

| file | content |
|---|---|
| `componentA.csv` | per-dataset training time, prediction time, model bytes, peak RSS and accuracy, for the dense k-PGM (`kpgm`), the k-PGM from explicit features (`kpgm_features`), the Rc-PGM (`rcpgm`) and the Rc-PGM with prediction by projection (`rcpgm_proj`), at the copy numbers of Table 7 (Table 8) |
| `componentA_meta.json` | environment of the run, the file the copy numbers were read from, per-dataset thresholds with the rank retained by the fit (`rank`, the `r_{G^c}` of Table 7), argmax agreement of the equivalence check with the Rc-PGM (`argmax_agreement`: dense k-PGM; `argmax_agreement_features`: k-PGM from explicit features; `argmax_agreement_projection`: Rc-PGM with prediction by projection) |
| `componentB/<dataset>/componentB.csv` | the same quantities along the sweep over `N`, for the four realizations, at the copy numbers of `config.SWEEPS`: Skin Segmentation (`c = 2 … 7`, `N = 25 … 8000`), MAGIC Gamma Telescope (`c = 2, 3, 4`), Pendigits and Letter Recognition (`c = 2, 3`), the last three up to `N = 16000` or the samples available |
| `componentB/<dataset>/componentB_meta.json` | environment, number of features and classes, the copy numbers, the thresholds of each `c` at the largest `N` with the rank retained there, the rank at every `N`, the sweep grid, the pool of training samples and the test-set size |
| `componentB/<dataset>/componentB_crossovers.csv` | for each `c` and quantity, the threshold, the empirical crossover of the dense k-PGM and the Rc-PGM, and their ratio; for the training memory, also the threshold of the peak of the implementation (`theoretical_impl`) |
| `componentB/<dataset>/componentB_crossovers_dense_features.csv` | the same for the dense k-PGM and the k-PGM from explicit features |
| `componentB/<dataset>/componentB_crossovers_features.csv` | the empirical crossover of the k-PGM from explicit features and the Rc-PGM, which has no threshold |
| `componentB/<dataset>/componentB_crossovers_projection.csv` | the empirical crossovers of the Rc-PGM with prediction by projection against the dense k-PGM, the Rc-PGM and the k-PGM from explicit features (`pair`); against the dense k-PGM, for prediction time and stored model, the thresholds of the k-PGM from explicit features (`feat_pred_thr`, `feat_model_thr`) and the ratio. Its prediction and its stored model are those of the k-PGM from explicit features, and its fit is that of the Rc-PGM up to the operators `F_j`: in the quantities that two realizations share, the crossovers are within the run-to-run dispersion |
| `componentB/<dataset>/componentB_crossover_c{c}.png`, `.pdf` | one figure per copy number, as written by the harness |
| `componentB/<dataset>/componentB_crossover_all.png`, `.pdf` | every copy number on one page, drawn from `componentB.csv` by `pgm bench replot --combined` (the figures of the appendix of the paper) |
| `componentB/componentB_summary.csv` | the first three tables of every dataset in one file |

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

Components A and B (this directory) were produced on 2026-12-23 and
2026-12-24 by the code at tag `v1.2.2-rc2` (commit `b23f461`);
`results_selection/` and `results_diagnostics/` on 2026-12-19 and 2026-12-20
by the code at tag `v1.2.1-rc1` (commit `1509a2f`). Both ran on the machine
described in `docs/environment.md`, in the locked environment, with one BLAS
thread and the truncation threshold `BASE_TOL = 1e-10` on the spectrum of `σ`:

```bash
# v1.2.1-rc1
pgm diag povm --mem-limit-gb 500
pgm select
pgm paper tables > results_selection/tables.tex
# v1.2.2-rc2
pgm bench b --reps 3 --sweep-datasets <dataset>   # skin, pendigits, letter, magic
pgm bench a --reps 5 --mem-limit-gb 500
```

Component B was run one dataset at a time; the summary is rebuilt from every
dataset directory present, so it is the same as that of a single invocation.
No configuration was skipped. The figures were drawn afterwards from
`componentB.csv` by `pgm bench replot` and `pgm bench replot --combined`.

`v1.2.2-rc2` differs from `v1.2.1-rc1` in the two realizations in the
symmetric subspace, and in nothing that `pgm select` or `pgm diag povm`
depend on:

- the reduced representation of a vector is computed for all its `d_sym`
  coordinates at once, from the powers of each component, multiplying for
  each coordinate only the components with a nonzero exponent, at most
  `min(c, d)`, instead of one coordinate at a time; the result is the same to
  the last bit (`tests/test_vectorized_map_and_projection.py`), so the
  classifiers, the retained ranks and the residuals of `povm.csv` are
  unchanged;
- the k-PGM from explicit features computes the occupation sequences and the
  multinomial factors (Steps a-b) in the fit and reuses them in prediction;
- the prediction of the Rc-PGM no longer copies its operators, nor the test
  block once per class;
- the Rc-PGM takes the option `prediction="projection"`, measured as
  `rcpgm_proj`: it keeps the basis `V_r` and the `l` matrices `M_j` of its
  Step 5 instead of the operators `F_j`, and predicts by projection.

Against the runs of `v1.2.1-rc1`, kept at tag `v1.2.1`, the accuracies and the
stored models of the three realizations measured there are identical, and the
timings of the dense k-PGM agree within the run-to-run dispersion.
The threshold of the training memory of the k-PGM from explicit features
(`feat_mem_thr`), which counts the class matrices `M_j`, was added afterwards
to the metadata, and the training-memory rows of
`componentB_crossovers_dense_features.csv` were recomputed with it from the
same measurements, which are unchanged.
`tests/test_deposited_results.py` recomputes every threshold and every
crossover table from the files.
