"""The three advantage conditions, and the table the paper builds from them.

These are the inequalities of Subsection "Rc-PGM versus k-PGM". They are exact
arithmetic in N, l, d and the retained rank, not estimates, so they can be
checked against the published table row by row.
"""

from __future__ import annotations

import math

import pytest

# Table 7 of the manuscript, verbatim: name, N, d (encoded), c, l, d_sym,
# r_{G^c}, and the three advantage flags in the order training time, training
# memory, prediction. This is the golden oracle: if a change to the formulas
# moves any of these, it has changed a published claim.
TABLE7 = [
    ("analcatdata_dmft", 629, 5, 4, 6, 70, 50, True, False, True),
    ("balance-scale", 500, 5, 1, 3, 5, 5, True, True, True),
    ("car", 1381, 7, 9, 4, 5005, 1230, False, False, False),
    ("cleveland-nominal", 242, 8, 1, 5, 8, 8, True, True, True),
    ("cloud", 86, 8, 1, 4, 8, 8, True, True, True),
    ("confidence", 57, 4, 5, 6, 56, 21, False, False, False),
    ("ecoli", 261, 8, 8, 5, 6435, 137, False, False, False),
    ("haberman", 244, 4, 1, 2, 4, 4, True, True, True),
    ("iris", 120, 5, 2, 3, 15, 15, True, False, True),
    ("led7", 2560, 8, 4, 10, 330, 99, True, False, False),
    ("new-thyroid", 172, 6, 5, 3, 252, 31, False, False, False),
]


@pytest.mark.parametrize("row", TABLE7, ids=lambda r: r[0])
def test_table7_row_reproduces(harness, row):
    """Every flag printed in Table 7 follows from the tabulated quantities,
    also with the summed proxies: no published flag changes."""
    _, n, d, c, l, d_sym, r_gc, win_time, win_mem, win_pred = row
    thr = harness.thresholds(N=n, d_raw=d - 1, c=c, l=l, r_g=r_gc)

    assert thr["dsym"] == d_sym
    assert (n > thr["tr_time_thr"]) is win_time
    assert (n > thr["tr_mem_thr"]) is win_mem
    assert (n > thr["pred_thr"]) is win_pred


@pytest.mark.parametrize("row", TABLE7, ids=lambda r: r[0])
def test_retained_rank_within_its_bound(row):
    """r_{G^c} <= min(N, d_sym), the consistency bound the Note claims."""
    _, n, _, _, _, d_sym, r_gc, *_ = row
    assert r_gc <= min(n, d_sym)


def test_dsym_is_the_symmetric_subspace_dimension(harness):
    """d_sym = C(d + c - 1, c) on the encoded dimension, d = d_raw + 1."""
    for d_raw in range(1, 10):
        for c in range(1, 10):
            assert harness.dsym_of(d_raw, c) == math.comb(d_raw + c, c)
    # c = 1 leaves the space untouched.
    assert harness.dsym_of(7, 1) == 8


def test_threshold_formulas(harness):
    """The thresholds are the roots of the summed proxies (Rc-PGM against the
    dense k-PGM): a cubic for training time, quadratics for training memory,
    linear for prediction time and stored model."""
    n, d_raw, c, l, r = 1000, 4, 3, 5, 17
    thr = harness.thresholds(N=n, d_raw=d_raw, c=c, l=l, r_g=r)
    d_sym, d = math.comb(d_raw + c, c), d_raw + 1

    a = thr["tr_time_thr"] / d_sym
    delta = d / d_sym
    assert a**3 + delta * a**2 - (1 + delta) * a - l == pytest.approx(0, abs=1e-9)
    assert thr["tr_mem_thr"] ** 2 == pytest.approx(
        (d_sym**2 + d_sym) * thr["tr_mem_thr"] + l * d_sym**2
    )
    assert thr["pred_thr"] == pytest.approx((d * d_sym + l * d_sym**2) / (d + r))
    assert thr["model_thr"] == pytest.approx(l * d_sym**2 / (d + r))


def test_retained_rank_defaults_to_its_upper_bound(harness):
    """Without a measured rank the conditions use min(N, d_sym), the worst case."""
    n, d_raw, c, l = 500, 4, 3, 5
    d_sym = math.comb(d_raw + c, c)
    assert harness.thresholds(N=n, d_raw=d_raw, c=c, l=l)["pred_thr"] == pytest.approx(
        harness.thresholds(N=n, d_raw=d_raw, c=c, l=l, r_g=min(n, d_sym))["pred_thr"]
    )


@pytest.mark.parametrize("row", TABLE7, ids=lambda r: r[0])
def test_training_conditions_are_monotone_in_the_copy_number(harness, row):
    """The two training conditions hold on an initial segment of copy numbers.

    Their thresholds depend on c only through d_sym, which grows with c, while
    N and l do not: once a training condition fails it fails for every larger
    c. The prediction condition also depends on the retained rank r_{G^c},
    which changes with c in a data-dependent way, so no such property is
    claimed for it; `pgm select` evaluates it at every c with the rank of
    that c.
    """
    _, n, d, _, l, *_ = row
    for name in ("tr_time_thr", "tr_mem_thr"):
        holds = [
            n > harness.thresholds(N=n, d_raw=d - 1, c=c, l=l)[name]
            for c in range(1, 10)
        ]
        # True* False* : no True may follow a False.
        assert holds == sorted(holds, reverse=True), f"{name} not monotone in c"
