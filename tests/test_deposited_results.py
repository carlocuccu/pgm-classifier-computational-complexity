"""The runs deposited with the code: results_benchmark/, results_selection/
and results_diagnostics/.

These are the numbers Tables 7 and 8, Figure 4 and the appendices report. The
files are committed on purpose, so they can be checked: not the timings, which
belong to a machine, but everything that does not depend on one -- the
equivalence of the classifiers, the copy numbers and where they came from, the
thresholds recorded beside each run, the sweep grid, the crossovers derived
from the measurements, the residuals of the measurement, and the protocol the
runs declare they followed.
"""

from __future__ import annotations

import csv
import json

import pytest

DATASETS = ["skin", "magic", "pendigits", "letter"]
METHODS = ["kpgm", "kpgm_features", "rcpgm", "rcpgm_proj"]
TABLE8 = ["balance-scale", "haberman", "iris", "led7", "ecoli", "car"]
PAIRS = 3
QUANTITIES = 4


def _rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def results(repo_root):
    bench = repo_root / "results_benchmark"
    if not (bench / "componentB" / "componentB_summary.csv").exists():
        pytest.skip("no deposited run in results_benchmark/")
    from pgm_complexity.paper import load_b_runs

    selection = repo_root / "results_selection"
    diagnostics = repo_root / "results_diagnostics"
    return {
        "dir": bench,
        "a": _rows(bench / "componentA.csv"),
        "a_meta": json.loads((bench / "componentA_meta.json").read_text()),
        "b_runs": load_b_runs(bench),
        "summary": _rows(bench / "componentB" / "componentB_summary.csv"),
        "selection": _rows(selection / "selection.csv"),
        "sweep": _rows(selection / "selection_sweep.csv"),
        "s_meta": json.loads((selection / "selection_meta.json").read_text()),
        "povm": _rows(diagnostics / "povm.csv"),
        "p_meta": json.loads((diagnostics / "povm_meta.json").read_text()),
    }


def _n(row) -> int:
    return int(float(row["N"]))


def by_method(rows, method, c=None):
    out = [r for r in rows if r["method"] == method]
    if c is not None:
        out = [r for r in out if int(float(r["c"])) == c]
    return sorted(out, key=_n)


def _cases():
    from pgm_complexity.config import SWEEPS

    return [(name, c) for name in DATASETS for c in SWEEPS[name]["copies"]]


# --------------------------------------------------------------------------
# Table 7 and the copy-number sweep (pgm select)
# --------------------------------------------------------------------------
def test_one_selected_copy_number_per_dataset(results):
    selected = [r for r in results["sweep"] if r["selected"] == "True"]
    assert len(selected) == len({r["dataset"] for r in results["sweep"]}) == 11
    assert {r["dataset"]: r["c"] for r in selected} == {
        r["dataset"]: r["c"] for r in results["selection"]
    }


def test_the_selection_follows_the_one_standard_error_rule(results):
    from pgm_complexity.selection import select_copy_number

    datasets = {r["dataset"] for r in results["sweep"]}
    for name in datasets:
        rows = sorted(
            (r for r in results["sweep"] if r["dataset"] == name),
            key=lambda r: int(r["c"]),
        )
        copies = [int(r["c"]) for r in rows]
        chosen = select_copy_number(
            [float(r["cv_mean"]) for r in rows],
            [float(r["cv_se"]) for r in rows],
            copies,
        )
        assert chosen == next(int(r["c"]) for r in rows if r["selected"] == "True")


def test_the_flags_of_the_sweep_follow_from_its_columns(results, harness):
    for r in results["sweep"]:
        thr = harness.thresholds(
            N=int(r["N"]),
            d_raw=int(r["d_enc"]) - 1,
            c=int(r["c"]),
            l=int(r["l"]),
            r_g=int(r["r_Gc"]),
        )
        assert int(r["dsym"]) == thr["dsym"]
        assert int(r["r_Gc"]) <= min(int(r["N"]), int(r["dsym"]))
        assert (r["win_tr_time"] == "True") is (int(r["N"]) > thr["tr_time_thr"])
        assert (r["win_tr_mem"] == "True") is (int(r["N"]) > thr["tr_mem_thr"])
        assert (r["win_pred"] == "True") is (int(r["N"]) > thr["pred_thr"])


# --------------------------------------------------------------------------
# Component A (Table 8)
# --------------------------------------------------------------------------
def test_component_a_ran_at_the_selected_copy_numbers(results):
    chosen = {r["dataset"]: r for r in results["selection"]}
    measured = {r["dataset"]: r for r in by_method(results["a"], "kpgm")}
    assert set(measured) == set(TABLE8)
    assert results["a_meta"]["copy_numbers_from"] == "results_selection/selection.csv"
    for name, row in measured.items():
        assert int(float(row["c"])) == int(chosen[name]["c"]), name
        assert _n(row) == int(chosen[name]["N"]), name
        # Same split, same model: the test accuracy of Table 7.
        assert float(row["accuracy"]) == pytest.approx(
            float(chosen[name]["test_acc"]), abs=1e-12
        ), name


def test_component_a_classifiers_agree(results):
    """The four realizations of the k-PGM are one classifier: the same test
    labels, hence the same accuracy, on every dataset of Table 8."""
    groups = [by_method(results["a"], m) for m in METHODS]
    names = [x["dataset"] for x in groups[0]]
    assert all([x["dataset"] for x in g] == names for g in groups)
    for cells in zip(*groups, strict=True):
        assert len({x["accuracy"] for x in cells}) == 1, cells[0]["dataset"]
    for m in results["a_meta"]["meta"]:
        assert m["argmax_agreement"] == 1.0, m["dataset"]
        assert m["argmax_agreement_features"] == 1.0, m["dataset"]
        assert m["argmax_agreement_projection"] == 1.0, m["dataset"]


def _check_implementation_memory_threshold(recorded, recomputed):
    """From v1.2.1 the threshold of the implementation's peak is recomputed
    from the code; the per-class threshold of the runs of v1.2.0-rc1 depended
    on the class proportions and is only checked against the batched one."""
    if "tr_mem_thr_impl" in recorded:
        assert recomputed["tr_mem_thr_impl"] == pytest.approx(
            recorded["tr_mem_thr_impl"]
        )
        per_impl = recorded["tr_mem_thr_impl"]
    else:
        per_impl = recorded["tr_mem_thr_class"]
    assert per_impl <= recorded["tr_mem_thr"] + 1e-9


def test_component_a_thresholds_follow_from_the_code(results, harness):
    """The thresholds recorded beside Component A are those the code computes
    with the rank retained by the fit, which is the rank of Table 7 (same
    split, same copy number). The threshold of the implementation's memory
    peak is recorded as tr_mem_thr_impl from v1.2.1 (tr_mem_thr_class, with
    the fraction of the largest class, in the runs of v1.2.0-rc1, whose
    Rc-PGM formed the densities of a class one by one)."""
    meta = {m["dataset"]: m for m in results["a_meta"]["meta"]}
    chosen = {r["dataset"]: r for r in results["selection"]}
    for row in by_method(results["a"], "kpgm"):
        recorded = meta[row["dataset"]]
        assert recorded["rank"] == int(chosen[row["dataset"]]["r_Gc"]), row["dataset"]
        recomputed = harness.thresholds(
            N=_n(row),
            d_raw=int(float(row["d"])),
            c=int(float(row["c"])),
            l=int(float(row["l"])),
            r_g=recorded["rank"],
        )
        assert recorded["pred_thr"] == pytest.approx(
            float(chosen[row["dataset"]]["pred_thr"])
        ), row["dataset"]
        _check_implementation_memory_threshold(recorded, recomputed)
        for key in ("dsym", "tr_time_thr", "tr_mem_thr", "pred_thr", "model_thr"):
            assert recomputed[key] == pytest.approx(recorded[key]), (
                row["dataset"],
                key,
            )
        for key in ("feat_tr_thr", "feat_mem_thr", "feat_pred_thr", "feat_model_thr"):
            assert recomputed[key] == pytest.approx(recorded[key]), (
                row["dataset"],
                key,
            )


# --------------------------------------------------------------------------
# Component B (the crossover figures and tables, one directory per dataset)
# --------------------------------------------------------------------------
def test_component_b_swept_every_dataset_of_the_configuration(results):
    from pgm_complexity.sweep import settings

    assert list(results["b_runs"]) == DATASETS
    for name, (b, meta) in results["b_runs"].items():
        conf = settings(name, pool=meta["pool"])
        assert meta["dataset"] == name
        assert meta["copies"] == conf["copies"], name
        assert meta["grid"] == conf["grid"], name
        assert meta["test_size"] == 2000, name
        assert meta["methods"] == METHODS, name
        for c in meta["copies"]:
            # The subsets are stratified: each class gets its share of N,
            # rounded and at least one, so a size may differ from the grid
            # point by up to l; the four realizations see the same subset.
            sizes = [[_n(r) for r in by_method(b, m, c)] for m in METHODS]
            assert all(s == sizes[0] for s in sizes), (name, c)
            assert len(sizes[0]) == len(meta["grid"]), (name, c)
            for n, point in zip(sizes[0], meta["grid"], strict=True):
                assert abs(n - point) <= meta["l"], (name, c, n, point)


@pytest.mark.parametrize(("name", "c"), _cases())
def test_component_b_thresholds_follow_from_the_code(results, harness, name, c):
    """The thresholds recorded beside the run are those the code computes at
    the largest N, with the rank retained there. The threshold of the
    implementation's memory peak: see test_component_a_thresholds_follow_from_the_code."""
    b, meta = results["b_runs"][name]
    row = by_method(b, "kpgm", c)[-1]
    recorded = meta["thresholds"][str(c)]
    recomputed = harness.thresholds(
        N=_n(row),
        d_raw=meta["d_raw"],
        c=c,
        l=meta["l"],
        r_g=meta["ranks"][str(c)][str(_n(row))],
    )
    for key in (
        "dsym",
        "tr_time_thr",
        "tr_mem_thr",
        "pred_thr",
        "model_thr",
        "feat_tr_thr",
        "feat_mem_thr",
        "feat_pred_thr",
        "feat_model_thr",
    ):
        assert recomputed[key] == pytest.approx(recorded[key]), (name, c, key)
    _check_implementation_memory_threshold(recorded, recomputed)


def test_the_classifiers_agree_where_n_exceeds_dsym(results, harness):
    """The four realizations are one classifier. Where N < d_sym a test vector
    can lie, to rounding, outside the retained subspace: its scores without the
    completion are near zero, and the completion of the Rc-PGM, equal for every
    class, can turn them into a tie. The deposited runs have two such cells,
    both on Skin Segmentation (N = 25 at c = 6 and 7)."""
    differing = []
    for name, (b, meta) in results["b_runs"].items():
        for c in meta["copies"]:
            ds = harness.dsym_of(meta["d_raw"], c)
            for n in meta["grid"]:
                acc = {
                    r["accuracy"] for r in b if int(float(r["c"])) == c and _n(r) == n
                }
                if len(acc) > 1:
                    differing.append((name, c, n))
                    assert n < ds, (name, c, n)
    assert differing == [("skin", 6, 25), ("skin", 7, 25)]


@pytest.mark.parametrize("name", DATASETS)
def test_the_crossover_tables_follow_from_the_measurements(results, name):
    from pgm_complexity.crossovers import (
        crossover_table,
        dense_features_crossover_table,
        features_crossover_table,
    )
    from pgm_complexity.paper import _thresholds_by_c

    b, meta = results["b_runs"][name]
    infos = _thresholds_by_c(b, meta)
    where = results["dir"] / "componentB" / name
    for table, filename in (
        (crossover_table(b, infos), "componentB_crossovers.csv"),
        (
            dense_features_crossover_table(b, infos),
            "componentB_crossovers_dense_features.csv",
        ),
        (features_crossover_table(b), "componentB_crossovers_features.csv"),
    ):
        deposited = _rows(where / filename)
        assert len(table) == len(deposited) == QUANTITIES * len(meta["copies"])
        for new, old in zip(table, deposited, strict=True):
            assert str(new["c"]) == old["c"] and new["quantity"] == old["quantity"]
            assert new["status"] == old["status"], (filename, new["c"])
            if new["empirical"] is not None:
                assert new["empirical"] == pytest.approx(float(old["empirical"]))


@pytest.mark.parametrize("name", DATASETS)
def test_the_projection_table_follows_from_the_measurements(results, name):
    """The Rc-PGM with prediction by projection against the other three
    realizations: three pairs, four quantities, every copy number."""
    from pgm_complexity.crossovers import projection_crossover_table
    from pgm_complexity.paper import _thresholds_by_c

    b, meta = results["b_runs"][name]
    table = projection_crossover_table(b, _thresholds_by_c(b, meta))
    deposited = _rows(
        results["dir"] / "componentB" / name / "componentB_crossovers_projection.csv"
    )
    assert len(table) == len(deposited) == 3 * QUANTITIES * len(meta["copies"])
    for new, old in zip(table, deposited, strict=True):
        assert (str(new["c"]), new["pair"], new["quantity"]) == (
            old["c"],
            old["pair"],
            old["quantity"],
        )
        assert new["status"] == old["status"], (name, new["c"], new["pair"])
        if new["empirical"] is not None:
            assert new["empirical"] == pytest.approx(float(old["empirical"]))


def test_the_summary_follows_from_the_measurements(results):
    from pgm_complexity.paper import b_summary

    summary = b_summary(results["b_runs"])
    deposited = results["summary"]
    cases = len(_cases())
    assert len(summary) == len(deposited) == PAIRS * QUANTITIES * cases
    for new, old in zip(summary, deposited, strict=True):
        assert (new["dataset"], str(new["c"]), new["pair"], new["quantity"]) == (
            old["dataset"],
            old["c"],
            old["pair"],
            old["quantity"],
        )
        assert new["status"] == old["status"]
        if new["empirical"] is not None:
            assert new["empirical"] == pytest.approx(float(old["empirical"]))


@pytest.mark.parametrize(("name", "c"), _cases())
def test_the_rcpgm_model_is_the_same_size_at_every_n(results, name, c):
    """Its stored model is the l densities of size d_sym x d_sym, whatever N."""
    b, meta = results["b_runs"][name]
    sizes = {int(r["model_bytes"]) for r in by_method(b, "rcpgm", c)}
    assert len(sizes) == 1
    ds = meta["thresholds"][str(c)]["dsym"]
    floats = sizes.pop() / 8
    assert meta["l"] * ds * ds <= floats <= meta["l"] * ds * (ds + 2)


@pytest.mark.parametrize(("name", "c"), _cases())
def test_the_feature_model_is_set_by_the_retained_rank(results, name, c):
    """The k-PGM with explicit features stores a d_sym x r basis and l
    matrices r x r; it grows with N only through the rank r <= d_sym."""
    b, meta = results["b_runs"][name]
    ds, l = meta["thresholds"][str(c)]["dsym"], meta["l"]
    for row in by_method(b, "kpgm_features", c):
        r = meta["ranks"][str(c)][str(_n(row))]
        assert r <= min(_n(row), ds)
        floats = int(row["model_bytes"]) / 8
        assert ds * r + l * r * r <= floats <= ds * r + l * r * r + 2 * (ds + r) + l


@pytest.mark.parametrize(("name", "c"), _cases())
def test_the_projection_model_is_a_basis_and_l_small_matrices(results, name, c):
    """The Rc-PGM with prediction by projection stores a d_sym x r basis and l
    matrices r x r, with r the rank retained by its own fit (r <= d_sym). With
    r close to d_sym this exceeds the l densities of the Rc-PGM by about
    d_sym r, which the runs show at small c."""
    b, meta = results["b_runs"][name]
    ds, l = meta["thresholds"][str(c)]["dsym"], meta["l"]
    for row in by_method(b, "rcpgm_proj", c):
        floats = int(row["model_bytes"]) / 8
        fits = [
            r
            for r in range(1, min(_n(row), ds) + 1)
            if ds * r + l * r * r <= floats <= ds * r + l * r * r + 2 * (ds + r) + l
        ]
        assert fits, (name, c, _n(row))


@pytest.mark.parametrize(("name", "c"), _cases())
def test_the_dense_kpgm_model_grows_with_n(results, name, c):
    b, _ = results["b_runs"][name]
    sizes = [int(r["model_bytes"]) for r in by_method(b, "kpgm", c)]
    assert sizes == sorted(sizes)
    assert sizes[-1] > 100 * sizes[0]


@pytest.mark.parametrize(("name", "c"), _cases())
def test_the_figure_is_deposited_next_to_the_numbers(results, name, c):
    where = results["dir"] / "componentB" / name
    for ext in ("png", "pdf"):
        assert (where / f"componentB_crossover_c{c}.{ext}").exists()


# --------------------------------------------------------------------------
# Residuals of the measurement (pgm diag povm)
# --------------------------------------------------------------------------
def test_the_measurement_is_complete_and_positive(results):
    rows = results["povm"]
    assert len(rows) == 11 * 9 and results["p_meta"]["skipped"] == []
    for r in rows:
        assert float(r["completeness_2"]) < 1e-5, (r["dataset"], r["c"])
        assert float(r["min_eig_F"]) > -1e-8, (r["dataset"], r["c"])
        assert int(r["rank_sigma"]) <= int(r["dim"])


# --------------------------------------------------------------------------
# The protocol the runs declare
# --------------------------------------------------------------------------
def _envs(results):
    yield "a_meta", results["a_meta"]["env"]
    for name, (_, meta) in results["b_runs"].items():
        yield name, meta["env"]
    yield "s_meta", results["s_meta"]["env"]
    yield "p_meta", results["p_meta"]["env"]


def test_the_runs_declare_the_measurement_protocol(results, harness):
    for which, env in _envs(results):
        assert env["threads"] == 1, which
        assert env["base_tol"] == harness.BASE_TOL, which
        assert "harmonize_tol" not in env, which
        assert env["torch"] is not None, which


def test_no_deposited_file_records_the_machine_path(results):
    for directory in ("results_benchmark", "results_selection", "results_diagnostics"):
        for path in (results["dir"].parent / directory).rglob("*"):
            if path.suffix in (".json", ".csv", ".tex"):
                assert "/home/" not in path.read_text(), path
