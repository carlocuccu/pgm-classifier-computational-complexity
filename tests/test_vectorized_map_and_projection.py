"""The vectorized reduced map, Steps a-b kept by the fit, and the Rc-PGM with
prediction by projection (v1.2.2).

1. The vectorized maps of the Rc-PGM and of the k-PGM with explicit features
   return, bit for bit, what the loops over the d_sym coordinates of v1.2.1
   returned (reference implementations copied below), and multiply only the
   components with a nonzero exponent: min(c, d) vectorized steps.
2. The k-PGM with explicit features computes Steps a-b in the fit and does not
   recompute them at prediction.
3. The Rc-PGM with prediction by projection keeps V_r and the M_j, whose sizes
   are d_sym r + l r^2 scalars, assigns the same class as the Rc-PGM and as the
   k-PGM with explicit features, and its scores are those of the Rc-PGM minus
   the completion term, which is the same for every class.
"""

from itertools import combinations_with_replacement
from math import comb, factorial

import numpy as np
import pytest
import torch

from pgm_complexity.bench.estimators import get_classifiers
from pgm_complexity.config import BASE_TOL


def _rc_loop(est, X):
    """Map of the Rc-PGM as in v1.2.1: a loop over the coordinates."""
    batch_size = X.shape[0]
    X_sym = torch.zeros((batch_size, len(est.occupation_numbers)), dtype=X.dtype)
    for i, n_tuple in enumerate(est.occupation_numbers):
        power_product = torch.ones(batch_size, dtype=X.dtype)
        for j in range(est.d):
            if n_tuple[j] > 0:
                power_product = power_product * torch.pow(X[:, j], n_tuple[j])
        X_sym[:, i] = est.multinomial_factors[i] * power_product
    return X_sym


def _features_loop(X_prime, c):
    """Map of the k-PGM with explicit features as in v1.2.1."""
    n, d = X_prime.shape
    columns = []
    for levels in combinations_with_replacement(range(d), c):
        counts = np.bincount(np.asarray(levels, dtype=np.int64), minlength=d)
        norm = factorial(c) / np.prod([factorial(int(k)) for k in counts])
        column = torch.full((n,), float(np.sqrt(norm)), dtype=X_prime.dtype)
        for t, k in enumerate(counts):
            if k > 0:
                column = column * X_prime[:, t] ** int(k)
        columns.append(column)
    return torch.stack(columns, dim=1)


def _data(n, d, l, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    X[0, 0] = 0.0  # an exact zero, raised to the power 0 and to positive powers
    y = rng.integers(0, l, size=n)
    y[:l] = np.arange(l)
    return X, y


@pytest.mark.parametrize(
    "d,c", [(2, 2), (3, 4), (4, 5), (6, 3), (5, 7), (10, 2), (16, 3), (10, 4)]
)
def test_rc_map_is_bitwise_the_loop(d, c):
    f = get_classifiers()
    X, y = _data(40, d, 3, seed=d * 10 + c)
    est = f["rcpgm"](c).fit(X, y)
    Xp = torch.nn.functional.normalize(
        torch.cat(
            [
                torch.tensor(X, dtype=torch.float64),
                torch.ones(len(X), 1, dtype=torch.float64),
            ],
            dim=1,
        ),
        p=2,
        dim=1,
    )
    assert torch.equal(est.map_batch_efficiently(Xp), _rc_loop(est, Xp))


@pytest.mark.parametrize(
    "d,c", [(2, 2), (3, 4), (4, 5), (6, 3), (5, 7), (10, 2), (16, 3), (10, 4)]
)
def test_features_map_is_bitwise_the_loop(d, c):
    f = get_classifiers()
    X, y = _data(40, d, 3, seed=d * 10 + c + 1)
    est = f["kpgm_features"](c).fit(X, y)
    Xp = est.X_prime_func(X, X.shape[0])
    assert torch.equal(est._symmetric_features(Xp), _features_loop(Xp, c))


@pytest.mark.parametrize("d,c", [(3, 2), (4, 7), (11, 4), (17, 2), (17, 3), (7, 9)])
def test_the_map_takes_min_c_d_steps(d, c):
    """Each coordinate has at most min(c, d) nonzero exponents, and the
    products of the map take that many vectorized steps, not d."""
    from qunica.classifiers.PGMHQC_gpu_cpu_dtype_Reduced_Low_Rank import (
        sym_power_slots,
    )

    occ = []
    for levels in combinations_with_replacement(range(d), c):
        occ.append(tuple(np.bincount(np.asarray(levels), minlength=d)))
    slots, top = sym_power_slots(torch.as_tensor(occ, dtype=torch.long))
    assert slots.shape == (comb(d + c - 1, c), min(c, d))
    assert top == c


def test_features_steps_ab_are_kept_by_the_fit(monkeypatch):
    f = get_classifiers()
    X, y = _data(60, 3, 2, seed=3)
    est = f["kpgm_features"](3).fit(X, y)
    d_enc = X.shape[1] + 1
    assert len(est._sym_occupations) == comb(d_enc + 2, 3)
    calls = []
    monkeypatch.setattr(type(est), "_sym_basis", lambda self, d: calls.append(d))
    est.predict(X[:10])
    assert calls == []


@pytest.mark.parametrize(
    "n,d,c,l", [(80, 3, 2, 2), (150, 3, 4, 3), (60, 4, 3, 4), (25, 3, 5, 2)]
)
def test_projection_variant(n, d, c, l):
    f = get_classifiers()
    X, y = _data(n, d, l, seed=n + c)
    Xt, _ = _data(50, d, l, seed=n + c + 99)
    rc = f["rcpgm"](c).fit(X, y)
    pr = f["rcpgm_proj"](c).fit(X, y)
    ft = f["kpgm_features"](c).fit(X, y)

    dsym = comb(d + 1 + c - 1, c)
    r = pr.rank_sigma_
    assert r == rc.rank_sigma_
    assert tuple(pr.V_.shape) == (dsym, r)
    assert tuple(pr.M_.shape) == (l, r, r)
    assert not hasattr(pr, "pgms_")

    s_rc, s_pr, s_ft = (m.predict_proba(Xt) for m in (rc, pr, ft))
    # Completion term of the Rc-PGM: (1/l) |P_ker z|^2, the same for every class.
    Xp = pr.map_batch_efficiently(
        torch.nn.functional.normalize(
            torch.cat(
                [
                    torch.tensor(Xt, dtype=torch.float64),
                    torch.ones(len(Xt), 1, dtype=torch.float64),
                ],
                dim=1,
            ),
            p=2,
            dim=1,
        )
    )
    proj = (Xp @ pr.V_).pow(2).sum(dim=1)
    completion = ((Xp.pow(2).sum(dim=1) - proj) / l).numpy()[:, None]
    np.testing.assert_allclose(s_rc - completion, s_pr, rtol=1e-8, atol=1e-10)
    # The k-PGM returns its scores renormalised to sum 1; its raw scores are
    # those of the projection.
    raw_ft = ft._scores(ft.X_prime_func(Xt, Xt.shape[0]))
    np.testing.assert_allclose(s_pr, raw_ft, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(
        s_ft, s_pr / s_pr.sum(axis=1, keepdims=True), rtol=1e-7, atol=1e-9
    )
    assert np.array_equal(pr.predict(Xt), rc.predict(Xt))
    assert np.array_equal(pr.predict(Xt), ft.predict(Xt))


def test_projection_option_is_validated():
    rmod = __import__(
        "qunica.classifiers.PGMHQC_gpu_cpu_dtype_Reduced_Low_Rank",
        fromlist=["PGMHQC_gpu_cpu_dtype"],
    )
    with pytest.raises(ValueError):
        rmod.PGMHQC_gpu_cpu_dtype(n_copies=2, tol=BASE_TOL, prediction="dense")
