# Every command the repository offers, in one place.
#
#   make setup     install the development environment (no PyTorch)
#   make estimators add PyTorch, for the classifiers and the -m torch tests
#   make lint      what CI checks: ruff, formatting
#   make test      the test suite; the estimator tests skip without PyTorch
#   make data      download and rebuild the fifteen datasets
#   make check     verify the datasets on disk against their digests, offline
#   make selftest  exercise the whole measurement pipeline, without PyTorch
#   make repro     reproduce every reported artefact from scratch
#   make figure    redraw Figure 4 from the deposited measurements
#   make numbers   re-derive every figure quoted in the empirical section
#   make lock      refresh uv.lock after changing the dependencies
#
# Each of these is `pgm <something>`; `uv run pgm --help` lists the
# command line in full.
#
# The reported measurements were taken in the locked environment of
# `make estimators`; docs/environment.md describes the machine.

.DEFAULT_GOAL := help
.PHONY: help setup estimators lock lint format test data check selftest repro \
        figure numbers clean

UV ?= uv

help:
	@grep -E '^#   ' Makefile | sed 's/^#   /  /'

# PyTorch is an extra, not a base dependency: the harness imports it lazily, so
# the datasets, the self-test, the figure and most of the tests need none of it.
setup:
	$(UV) sync --locked --group dev

estimators:
	$(UV) sync --locked --group dev --extra estimators

lock:
	$(UV) lock

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

test:
	$(UV) run pytest

data:
	$(UV) run pgm data fetch

check:
	$(UV) run pgm data check

selftest:
	$(UV) run pgm bench selftest

figure:
	$(UV) run pgm bench replot

numbers:
	$(UV) run pgm paper numbers

# The full reproduction, in the order of the deposited run. It overwrites the
# files in results_benchmark/, results_selection/ and results_diagnostics/
# (`git status` shows what changed). Component B sweeps the Skin Segmentation
# dataset up to N = 8000 and takes hours on one core; Component A and the POVM
# diagnostics reach about 200 GB of memory (car and ecoli at c = 9). This is
# the long path, not a smoke test. `make test` is the quick one.
repro: estimators data
	$(UV) run --extra estimators pgm diag povm --mem-limit-gb 500
	$(UV) run --extra estimators pgm select
	$(UV) run pgm paper tables > results_selection/tables.tex
	$(UV) run --extra estimators pgm bench b --reps 3
	$(UV) run --extra estimators pgm bench a --reps 5 --mem-limit-gb 500
	$(UV) run pgm paper numbers

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__
