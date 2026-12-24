"""The cost model behind the advantage conditions, term by term.

The thresholds of the paper are closed forms of the summed proxies; here they
are checked against a direct search over the proxies of each realization.
"""

from __future__ import annotations

import math

import pytest

from pgm_complexity.thresholds import (
    _cubic_threshold,
    cost_proxies,
    crossover,
    dsym_of,
    thresholds,
)

GRID = [
    (d_raw, c, l)
    for d_raw in (2, 3, 4, 7)
    for c in (1, 2, 3, 4, 5)
    for l in (2, 3, 6, 10)
]


@pytest.mark.parametrize("d_raw,c,l", GRID)
def test_training_time_threshold_matches_the_search(d_raw, c, l):
    """The root of the cubic is the exact crossover of the summed proxies,
    d N^2 of the dense k-PGM and N d d_sym of the Rc-PGM included."""
    thr = thresholds(1, d_raw, c, l)["tr_time_thr"]
    n_star = crossover("train_time", d_raw, c, l)
    assert n_star - 1 <= thr <= n_star + 1e-9


@pytest.mark.parametrize("delta", [1e-4, 0.05, 0.3, 1.0])
@pytest.mark.parametrize("l", [2, 3, 5, 10, 26, 100])
def test_cubic_root_is_unique_and_bounded(delta, l):
    """a* lies in (max(1, (l/2)^(1/3)), a_0(l)], a_0(l) < (2 l)^(1/3), and the
    cubic changes sign only there (Descartes' rule of signs)."""
    a = _cubic_threshold(delta, l)
    g = lambda x: x**3 + delta * x**2 - (1 + delta) * x - l  # noqa: E731
    assert abs(g(a)) < 1e-9 * l
    assert max(1.0, (l / 2) ** (1 / 3)) < a < (2 * l) ** (1 / 3)
    a0 = _cubic_threshold(1e-300, l)  # root of a^3 - a - l
    assert a <= a0 + 1e-12 and l ** (1 / 3) < a0
    xs = [a * k / 50 for k in range(1, 151)]
    assert all((g(x) > 0) == (x > a) for x in xs if abs(x - a) > 1e-9)


@pytest.mark.parametrize("d_raw,c,l", GRID)
def test_memory_thresholds_match_the_search(d_raw, c, l):
    """The quadratic roots are the exact crossovers of the two accountings."""
    thr = thresholds(1, d_raw, c, l)
    n_star = crossover("train_mem_impl", d_raw, c, l)
    assert n_star - 1 <= thr["tr_mem_thr_impl"] < n_star
    n_star = crossover("train_mem_batched", d_raw, c, l)
    assert n_star - 1 <= thr["tr_mem_thr"] < n_star


@pytest.mark.parametrize("d_raw,c,l", GRID)
def test_implementation_memory_threshold_is_of_order_d_sym(d_raw, c, l):
    """The implementation never holds the densities: N^2 > N d_sym + l d_sym^2,
    so N* = d_sym (1 + sqrt(1 + 4 l)) / 2, below the batched threshold."""
    ds = dsym_of(d_raw, c)
    thr = thresholds(1, d_raw, c, l)
    assert thr["tr_mem_thr_impl"] == pytest.approx(ds * (1 + (1 + 4 * l) ** 0.5) / 2)
    assert thr["tr_mem_thr_impl"] <= thr["tr_mem_thr"]


@pytest.mark.parametrize("d_raw,c,l", GRID)
def test_batched_memory_threshold_is_d_sym_squared_to_leading_order(d_raw, c, l):
    """N* = d_sym^2 + d_sym + l - O(l / d_sym): the R1 value d_sym^2 to leading
    order."""
    ds = dsym_of(d_raw, c)
    thr = thresholds(1, d_raw, c, l)["tr_mem_thr"]
    assert ds**2 + ds < thr <= ds**2 + ds + l


@pytest.mark.parametrize("d_raw,c,l", GRID)
def test_prediction_and_model_thresholds_match_the_search(d_raw, c, l):
    """(d d_sym + l d_sym^2) / (d + r) for the time, l d_sym^2 / (d + r) for
    the stored model."""
    r = 7
    thr = thresholds(1, d_raw, c, l, r_g=r)
    n_star = crossover("pred_time", d_raw, c, l, r_g=r)
    assert n_star - 1 <= thr["pred_thr"] < n_star
    n_star = crossover("pred_mem", d_raw, c, l, r_g=r)
    assert n_star - 1 <= thr["model_thr"] < n_star


@pytest.mark.parametrize("d_raw,c,l", GRID)
@pytest.mark.parametrize("n", [10, 100, 1000, 10**4, 10**5])
def test_rcpgm_training_never_beats_the_feature_dual(d_raw, c, l, n):
    """With unit constants the Rc-PGM has no training edge over the k-PGM
    with explicit features: both pay N d d_sym for the features, then
    N d_sym^2 + l d_sym^3 against N d_sym min(N, d_sym)."""
    ds = dsym_of(d_raw, c)
    p = cost_proxies(n, d_raw + 1, ds, l)
    assert p["kpgm_features"]["train_time"] <= p["rcpgm"]["train_time"]
    assert p["kpgm_features"]["train_mem"] <= p["rcpgm"]["train_mem_impl"]


@pytest.mark.parametrize("d_raw,c,l", GRID)
def test_feature_dual_prediction_does_not_depend_on_n(d_raw, c, l):
    """Prediction by projection: d d_sym + r d_sym + l r^2, for any N once
    the rank is fixed; the dense k-PGM grows with N."""
    ds, d, r = dsym_of(d_raw, c), d_raw + 1, 5
    small = cost_proxies(10 * ds, d, ds, l, r=r)
    large = cost_proxies(1000 * ds, d, ds, l, r=r)
    for key in ("pred_time", "pred_mem"):
        assert small["kpgm_features"][key] == large["kpgm_features"][key]
        assert small["kpgm"][key] < large["kpgm"][key]


@pytest.mark.parametrize("d_raw,c,l", GRID)
def test_feature_dual_beats_the_dense_dual_in_training_exactly_past_d_sym(d_raw, c, l):
    """In training time the two duals cross at N = d_sym. In training memory,
    with the class matrices M_j (l r^2) held by the fit, the k-PGM with
    explicit features is never the smaller for N <= d_sym and always beyond
    the full-rank threshold d_sym (1 + sqrt(1 + 4 l)) / 2; in between the
    exact condition N > q(d_sym, l r^2) decides, with the rank at N."""
    ds, d = dsym_of(d_raw, c), d_raw + 1
    full = ds * (1 + math.sqrt(1 + 4 * l)) / 2
    for n in range(1, int(3 * full) + 3):
        p = cost_proxies(n, d, ds, l)
        assert (p["kpgm_features"]["train_time"] < p["kpgm"]["train_time"]) is (n > ds)
        smaller = p["kpgm_features"]["train_mem"] < p["kpgm"]["train_mem"]
        r = min(n, ds)
        assert smaller is (n > thresholds(n, d_raw, c, l, r_g=r)["feat_mem_thr"])
        if n <= ds:
            assert not smaller
        if n > full:
            assert smaller


@pytest.mark.parametrize("d_raw,c,l", GRID)
def test_feature_thresholds_against_the_dense_dual_match_the_proxies(d_raw, c, l):
    """The feat_* thresholds of ``thresholds`` are where the proxies of the
    k-PGM with explicit features fall below those of the dense k-PGM, at the
    rank r recorded with them."""
    ds, d = dsym_of(d_raw, c), d_raw + 1
    for r in sorted({1, max(1, ds // 2), ds}):
        thr = thresholds(4 * ds, d_raw, c, l, r_g=r)
        assert thr["feat_tr_thr"] == ds
        assert thr["feat_mem_thr"] == pytest.approx(
            (ds + math.sqrt(ds * ds + 4 * l * r * r)) / 2
        )
        for key, metric in (
            ("feat_pred_thr", "pred_time"),
            ("feat_model_thr", "pred_mem"),
        ):
            for n in range(1, int(3 * thr[key]) + 3):
                p = cost_proxies(n, d, ds, l, r=r)
                cheaper = p["kpgm_features"][metric] < p["kpgm"][metric]
                assert cheaper is (n > thr[key]), (key, n)


def test_threshold_values():
    """The values recorded by the benchmarks and the tables."""
    thr = thresholds(500, 3, 5, 2)
    ds, d = 56, 4
    assert thr["dsym"] == ds
    assert thr["tr_mem_thr"] == pytest.approx(
        (ds**2 + ds + math.sqrt((ds**2 + ds) ** 2 + 8 * ds**2)) / 2
    )
    assert thr["tr_time_thr"] == pytest.approx(_cubic_threshold(d / ds, 2) * ds)
    assert thr["pred_thr"] == pytest.approx((d * ds + 2 * ds**2) / (d + ds))
    assert thr["model_thr"] == pytest.approx(2 * ds**2 / (d + ds))
    # The k-PGM with explicit features against the dense k-PGM, at r = d_sym.
    assert thr["feat_tr_thr"] == ds
    assert thr["feat_mem_thr"] == pytest.approx(ds * (1 + 3) / 2)
    assert thr["feat_pred_thr"] == pytest.approx(ds + 2 * ds**2 / (d + ds))
    assert thr["feat_model_thr"] == pytest.approx(3 * ds**2 / (d + ds))
