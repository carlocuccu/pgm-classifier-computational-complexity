"""Empirical crossovers of Component B, and the two components end to end.

The crossover is located from the data, not read off a figure: these tests fix
what it means on series whose answer is known, and run both components on a
small synthetic problem to check what they write.
"""

from __future__ import annotations

import csv
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from pgm_complexity.crossovers import (
    ABOVE,
    BELOW,
    CROSSED,
    DENSE_FEATURES_BELOW,
    FEATURES_ABOVE,
    PAIR_DENSE_FEATURES,
    PAIR_DENSE_RC,
    PAIR_FEATURES_RC,
    crossover_table,
    dense_features_crossover_table,
    empirical_crossover,
    features_crossover_table,
    fixed_cost_crossover_table,
    format_summary,
    summary_records,
)

N = [100, 200, 400, 800]


def test_crossover_between_the_bracketing_sizes():
    # k-PGM ~ N^2 / 300, Rc-PGM ~ N: equal at N = 300, between 200 and 400.
    k = [n * n / 300 for n in N]
    r = list(N)
    value, status = empirical_crossover(N, k, r)
    assert status == CROSSED
    assert value == pytest.approx(300, rel=1e-9)


def test_crossover_before_and_beyond_the_grid():
    assert empirical_crossover(N, [2, 2, 2, 2], [1, 1, 1, 1]) == (None, BELOW)
    assert empirical_crossover(N, [1, 1, 1, 1], [2, 2, 2, 2]) == (None, ABOVE)


def test_the_last_crossing_is_the_one_that_counts():
    """Noise around the threshold can cross back; the crossover is where the
    k-PGM becomes the more expensive and stays so."""
    k = [0.5, 2.0, 0.9, 4.0]
    r = [1.0, 1.0, 1.0, 1.0]
    value, status = empirical_crossover(N, k, r)
    assert status == CROSSED
    assert 400 < value < 800


def test_zero_readings_do_not_break_the_logarithm():
    value, status = empirical_crossover(N, [0, 1, 4, 16], [2, 2, 2, 2])
    assert status == CROSSED and 200 < value < 400


def _row(method, n, c, **fields):
    base = {"method": method, "N": n, "c": c}
    base.update(fields)
    return base


def test_table_has_one_record_per_copy_number_and_quantity():
    rows = []
    for c in (2, 3):
        for n in N:
            cost_k = dict.fromkeys(("fit_mean", "fit_rss_peak", "pred_mean"), n * n)
            cost_r = dict.fromkeys(
                ("fit_mean", "fit_rss_peak", "pred_mean"), 40000.0 * c
            )
            rows.append(_row("kpgm", n, c, model_bytes=n, **cost_k))
            rows.append(_row("rcpgm", n, c, model_bytes=300, **cost_r))
            rows.append(_row("kpgm_features", n, c, model_bytes=n, **cost_r))
    thr = {
        c: {
            "dsym": 10 * c,
            "tr_time_thr": 20.0,
            "tr_mem_thr": 100.0 * c,
            "tr_mem_thr_impl": 90.0 * c,
            "pred_thr": 250.0,
        }
        for c in (2, 3)
    }
    table = crossover_table(rows, thr)
    assert len(table) == 2 * 4
    time_c2 = next(t for t in table if t["c"] == 2 and t["quantity"] == "training time")
    assert time_c2["empirical"] == pytest.approx(math.sqrt(80000), rel=1e-9)
    assert time_c2["ratio"] == pytest.approx(math.sqrt(80000) / 20.0)
    mem = [t for t in table if t["quantity"].startswith("training memory")]
    assert all("theoretical_impl" in t for t in mem)
    model_c3 = next(t for t in table if t["c"] == 3 and t["quantity"] == "stored model")
    assert model_c3["empirical"] == pytest.approx(300, rel=1e-9)


def test_features_table_compares_the_two_explicit_realizations():
    """One record per copy number and quantity, without a theoretical
    threshold: where the k-PGM with explicit features becomes the more
    expensive of the two, if it does within the sweep."""
    rows = []
    other = ("fit_rss_peak", "pred_mean", "model_bytes")
    for c in (2, 3):
        for n in N:
            rows.append(_row("rcpgm", n, c, d=3, fit_mean=float(n),
                             **dict.fromkeys(other, 1.0)))  # fmt: skip
            # c = 2: n^2 / 300 against n, equal at N = 300; c = 3: always cheaper.
            fit = n * n / 300 if c == 2 else 0.5 * n
            rows.append(_row("kpgm_features", n, c, d=3, fit_mean=fit,
                             **dict.fromkeys(other, 0.5)))  # fmt: skip
    table = features_crossover_table(rows)
    assert len(table) == 2 * 4
    assert all("theoretical" not in t for t in table)
    t2 = next(t for t in table if t["c"] == 2 and t["quantity"] == "training time")
    t3 = next(t for t in table if t["c"] == 3 and t["quantity"] == "training time")
    assert t2["status"] == CROSSED and t2["empirical"] == pytest.approx(300, rel=1e-9)
    assert t3["status"] == FEATURES_ABOVE and t3["empirical"] is None
    assert {t["dsym"] for t in table if t["c"] == 2} == {10}


def test_dense_features_table_sets_the_crossover_against_its_threshold():
    """The dense k-PGM against the k-PGM with explicit features: the crossover
    and its ratio to the feat_* thresholds."""
    rows = []
    for c in (2, 3):
        for n in N:
            # c = 2: n^2 / 300 against n, equal at N = 300; c = 3: dense costlier.
            dense = n * n / 300 if c == 2 else 2.0 * n
            rows.append(_row("kpgm", n, c, **dict.fromkeys(
                ("fit_mean", "fit_rss_peak", "pred_mean", "model_bytes"), dense)))  # fmt: skip
            rows.append(_row("kpgm_features", n, c, **dict.fromkeys(
                ("fit_mean", "fit_rss_peak", "pred_mean", "model_bytes"), float(n))))  # fmt: skip
    thr = {
        c: {"dsym": 10 * c, "feat_tr_thr": 150.0, "feat_mem_thr": 180.0, "feat_pred_thr": 200.0,
            "feat_model_thr": 100.0}
        for c in (2, 3)
    }  # fmt: skip
    table = dense_features_crossover_table(rows, thr)
    assert len(table) == 2 * 4
    t2 = next(t for t in table if t["c"] == 2 and t["quantity"] == "training time")
    assert t2["empirical"] == pytest.approx(300, rel=1e-9)
    assert t2["theoretical"] == 150.0 and t2["ratio"] == pytest.approx(2.0)
    p2 = next(t for t in table if t["c"] == 2 and t["quantity"] == "prediction time")
    assert p2["ratio"] == pytest.approx(1.5)
    t3 = next(t for t in table if t["c"] == 3 and t["quantity"] == "training time")
    assert t3["status"] == DENSE_FEATURES_BELOW and t3["ratio"] is None
    # A run without feat_* thresholds (up to v1.1.0) still gives the crossover.
    old = dense_features_crossover_table(rows, {2: {"dsym": 20}})
    assert old[0]["theoretical"] is None and old[0]["empirical"] is not None


def test_fixed_cost_estimate_sets_aside_the_part_independent_of_n():
    """The k-PGM with explicit features costs 0.05 s more than the dense k-PGM
    at the smallest N, then grows as 1e-4 N against 1e-6 N^2. Setting the
    excess aside leaves 1e-4 (N - 9) + 1e-6 * 9, equal to the dense cost at
    N = 10 and N = 90; the crossover moves from about 280 to 90."""
    grid = [10, 20, 40, 60, 80, 100, 150, 200, 400, 800, 1600]
    rows = []
    for n in grid:
        rows.append(_row("kpgm", n, 2, fit_mean=1e-6 * n * n))
        rows.append(_row("kpgm_features", n, 2, fit_mean=0.05 + 1e-4 * n))
    thr = {2: {"dsym": 100}}
    raw, _ = empirical_crossover(
        grid, [1e-6 * n * n for n in grid], [0.05 + 1e-4 * n for n in grid]
    )
    (est,) = fixed_cost_crossover_table(rows, thr)
    assert raw > 250
    assert est["fixed"] == pytest.approx(0.05 + 1e-3 - 1e-4)
    assert est["status"] == CROSSED
    assert est["empirical"] == pytest.approx(90, rel=0.02)
    assert est["ratio"] == pytest.approx(est["empirical"] / 100)


def test_fixed_cost_estimate_says_nothing_where_the_dense_kpgm_leads_at_once():
    grid = [10, 20, 40, 80]
    rows = []
    for n in grid:
        rows.append(_row("kpgm", n, 2, fit_mean=1e-3 * n * n))
        rows.append(_row("kpgm_features", n, 2, fit_mean=0.05 + 1e-4 * n))
    (est,) = fixed_cost_crossover_table(rows, {2: {"dsym": 5}})
    assert est["status"] == DENSE_FEATURES_BELOW and est["ratio"] is None


def test_summary_gathers_the_three_pairs_of_every_dataset():
    rec = {"c": 2, "dsym": 10, "quantity": "training time", "empirical": 140.0,
           "status": CROSSED, "theoretical": 14.0, "ratio": 10.0}  # fmt: skip
    beyond = {"c": 2, "dsym": 10, "quantity": "training time", "empirical": None,
              "status": FEATURES_ABOVE}  # fmt: skip
    summary = []
    for name, d_raw, l in (("skin", 3, 2), ("letter", 16, 26)):
        summary += summary_records(
            name, d_raw, l,
            {PAIR_DENSE_RC: [rec], PAIR_DENSE_FEATURES: [rec],
             PAIR_FEATURES_RC: [beyond]},
        )  # fmt: skip
    assert len(summary) == 6
    assert {r["dataset"] for r in summary} == {"skin", "letter"}
    no_threshold = [r for r in summary if r["pair"] == PAIR_FEATURES_RC]
    assert all(r["theoretical"] is None and r["ratio"] is None for r in no_threshold)
    text = format_summary(summary)
    assert "140 (10.00)" in text and "beyond" in text
    assert text.splitlines()[1].startswith("skin")


# ---------------------------------------------------------------------------
# The two components on a small synthetic problem
# ---------------------------------------------------------------------------
@pytest.fixture
def synthetic(monkeypatch):
    """A two-class dataset in place of every real one."""
    from pgm_complexity.bench import components

    rng = np.random.default_rng(20261104)
    centres = np.array([[1.0, 0.2, -0.3], [-0.6, 0.9, 0.1]])
    X = np.vstack([c + 0.5 * rng.normal(size=(150, 3)) for c in centres])
    y = np.repeat([1.0, 2.0], 150)
    monkeypatch.setattr(components, "load_dataset", lambda name: (X.copy(), y.copy()))
    monkeypatch.setattr(components, "SWEEP_TEST", 60)
    return X, y


@pytest.mark.torch
def test_component_b_sweeps_every_dataset_and_copy_number_with_four_classifiers(
    synthetic, tmp_path
):
    """The same code for every dataset: here two names on the same synthetic
    data, each with its own directory, and one summary for both."""
    pytest.importorskip("torch")
    from pgm_complexity.bench.components import component_B

    args = SimpleNamespace(
        seed=1, reps=1, nmax=160, sweep=[40, 80, 160], copies=[2, 3],
        sweep_datasets=["skin", "magic"], outdir=str(tmp_path),
    )  # fmt: skip
    component_B(args)

    root = tmp_path / "componentB"
    for name in ("skin", "magic"):
        out = root / name
        with open(out / "componentB.csv") as fh:
            rows = list(csv.DictReader(fh))
        meta = json.loads((out / "componentB_meta.json").read_text())
        with open(out / "componentB_crossovers.csv") as fh:
            table = list(csv.DictReader(fh))

        assert {(r["method"], r["c"]) for r in rows} == {
            (m, c)
            for m in ("kpgm", "kpgm_features", "rcpgm", "rcpgm_proj")
            for c in ("2", "3")
        }
        assert meta["dataset"] == name and meta["grid"] == [40, 80, 160]
        assert meta["copies"] == [2, 3] and set(meta["thresholds"]) == {"2", "3"}
        assert all("feat_tr_thr" in info for info in meta["thresholds"].values())
        assert len(table) == 2 * 4
        for extra in ("features", "dense_features"):
            with open(out / f"componentB_crossovers_{extra}.csv") as fh:
                assert len(list(csv.DictReader(fh))) == 2 * 4
        with open(out / "componentB_crossovers_projection.csv") as fh:
            # three pairs, two copy numbers, four quantities
            assert len(list(csv.DictReader(fh))) == 3 * 2 * 4
        # The three classifiers are the same classifier.
        for c in ("2", "3"):
            for n in {r["N"] for r in rows}:
                acc = {r["accuracy"] for r in rows if r["c"] == c and r["N"] == n}
                assert len(acc) == 1
        for c in (2, 3):
            assert (out / f"componentB_crossover_c{c}.png").exists()

    with open(root / "componentB_summary.csv") as fh:
        summary = list(csv.DictReader(fh))
    # Two datasets, two copy numbers, three pairs, four quantities.
    assert len(summary) == 2 * 2 * 3 * 4
    assert {r["pair"] for r in summary} == {
        PAIR_DENSE_RC,
        PAIR_DENSE_FEATURES,
        PAIR_FEATURES_RC,
    }

    # The one-page figure is redrawn from what was written, one row per c.
    from pgm_complexity.figures import replot_B

    assert replot_B(root / "skin", combined=True) == 0
    assert (root / "skin" / "componentB_crossover_all.pdf").exists()
    assert (root / "skin" / "componentB_crossover_all.png").exists()

    # The report of the paper reads both datasets back.
    from pgm_complexity.paper import component_b_report
    from pgm_complexity.sweep import componentB_dirs

    assert list(componentB_dirs(tmp_path)) == ["skin", "magic"]
    runs = {
        name: (
            list(csv.DictReader((path / "componentB.csv").open())),
            json.loads((path / "componentB_meta.json").read_text()),
        )
        for name, path in componentB_dirs(tmp_path).items()
    }
    component_b_report(runs)


@pytest.mark.torch
def test_the_summary_gathers_datasets_swept_in_separate_runs(synthetic, tmp_path):
    """A sweep run one dataset at a time ends with the summary of all of them."""
    pytest.importorskip("torch")
    from pgm_complexity.bench.components import component_B

    for name in ("skin", "letter"):
        args = SimpleNamespace(
            seed=1, reps=1, nmax=80, sweep=[40, 80], copies=[2],
            sweep_datasets=[name], outdir=str(tmp_path),
        )  # fmt: skip
        component_B(args)

    with open(tmp_path / "componentB" / "componentB_summary.csv") as fh:
        summary = list(csv.DictReader(fh))
    assert [r["dataset"] for r in summary[:: 3 * 4]] == ["skin", "letter"]
    assert len(summary) == 2 * 3 * 4


@pytest.mark.torch
def test_component_a_reads_the_copy_numbers_of_pgm_select(synthetic, tmp_path):
    pytest.importorskip("torch")
    from pgm_complexity.bench.components import component_A

    selection = tmp_path / "selection.csv"
    selection.write_text("dataset,c,selected\niris,2,True\nhaberman,1,True\n")
    args = SimpleNamespace(
        include_cpgm=False, datasets=["iris", "haberman"], seed=42, reps=1,
        mem_limit_gb=8.0, cpgm_dim_limit=4100, outdir=str(tmp_path / "out"),
        selection=str(selection),
    )  # fmt: skip
    component_A(args)

    with open(tmp_path / "out" / "componentA.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert {(r["dataset"], r["c"]) for r in rows} == {("iris", "2"), ("haberman", "1")}
    assert {r["method"] for r in rows} == {
        "kpgm",
        "kpgm_features",
        "rcpgm",
        "rcpgm_proj",
    }
    meta = json.loads((tmp_path / "out" / "componentA_meta.json").read_text())
    for m in meta["meta"]:
        assert m["argmax_agreement"] == m["argmax_agreement_features"] == 1.0


def test_component_a_needs_a_selection(tmp_path):
    from pgm_complexity.bench.components import component_A

    args = SimpleNamespace(
        include_cpgm=False, datasets=["iris"], outdir=str(tmp_path),
        selection=str(tmp_path / "missing.csv"),
    )  # fmt: skip
    with pytest.raises(SystemExit, match="pgm select"):
        component_A(args)
