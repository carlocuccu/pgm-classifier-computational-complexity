"""Fit and prediction of the c-PGM as matrix products.

The c-PGM sums the c-fold densities of a class, (x x^T)^(x)c, as one matrix
product V^T V of the tensor powers v = x^(x)c of its rows, and scores a test
state as the quadratic form <v|F_i|v>, without forming the density of any
sample. The checks here are against the explicit densities, which the
estimator formed up to v1.2.0, and against the Rc-PGM, which defines the same
classifier.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.torch

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(90, 3))
    y = (X[:, 0] - 0.3 * X[:, 2] > 0.0).astype(int) + (X[:, 1] > 0.6).astype(int)
    Xte = rng.normal(size=(30, 3))
    return X, y, Xte


def _cpgm(**kw):
    from qunica.classifiers.PGMHQC_gpu_cpu_dtype import PGMHQC_gpu_cpu_dtype

    return PGMHQC_gpu_cpu_dtype(encoding="amplit", **kw)


def _rcpgm(**kw):
    from qunica.classifiers.PGMHQC_gpu_cpu_dtype_Reduced_Low_Rank import (
        PGMHQC_gpu_cpu_dtype,
    )

    return PGMHQC_gpu_cpu_dtype(encoding="amplit", **kw)


def _densities(model, X, c):
    """The c-fold densities of the rows of X, formed explicitly."""
    from qunica.classifiers.PGMHQC_gpu_cpu_dtype import X_prime_func

    Z = X_prime_func(model, X, X.shape[0])
    rho = torch.einsum("bi,bj->bij", Z, Z)
    out = rho
    for _ in range(c - 1):
        out = torch.einsum("nab,ncd->nacbd", out, rho).reshape(
            Z.shape[0], out.shape[1] * rho.shape[1], out.shape[2] * rho.shape[2]
        )
    return out


@pytest.mark.parametrize("c", [1, 2, 3])
def test_the_tensor_power_gives_the_kronecker_densities(data, c):
    from qunica.classifiers.PGMHQC_gpu_cpu_dtype import X_prime_func, kron_power

    X, _, _ = data
    model = _cpgm(n_copies=c)
    V = kron_power(X_prime_func(model, X, X.shape[0]), c)
    expected = _densities(model, X, c).sum(dim=0)
    np.testing.assert_allclose((V.T @ V).numpy(), expected.numpy(), atol=1e-12)


@pytest.mark.parametrize("c", [1, 2, 3])
@pytest.mark.parametrize("n_splits", [1, 3])
def test_pgm_scores_equal_the_trace_with_densities(data, c, n_splits):
    X, y, Xte = data
    model = _cpgm(n_copies=c, n_splits=n_splits).fit(X, y)
    rho = _densities(model, Xte, c)
    expected = torch.stack(
        [torch.einsum("bij,ji->b", rho, op) for op in model.pgms_], dim=1
    ).numpy()
    np.testing.assert_allclose(
        model.predict_proba(Xte), expected, rtol=1e-12, atol=1e-14
    )


@pytest.mark.parametrize("c", [1, 2])
def test_helstrom_scores_equal_the_trace_with_densities(data, c):
    X, y, Xte = data
    yb = (y > 0).astype(int)
    model = _cpgm(n_copies=c, measure="hels").fit(X, yb)
    rho = _densities(model, Xte, c)
    expected = torch.stack(
        [torch.einsum("bij,ji->b", rho, op) for op in model.proj_sums_], dim=1
    ).numpy()
    np.testing.assert_allclose(
        model.predict_proba(Xte), expected, rtol=1e-12, atol=1e-14
    )


@pytest.mark.parametrize("c", [1, 2, 3])
def test_the_cpgm_densities_do_not_depend_on_the_splits(data, c):
    X, y, Xte = data
    one, three = (_cpgm(n_copies=c, n_splits=k).fit(X, y) for k in (1, 3))
    np.testing.assert_allclose(
        one.pgms_.numpy(), three.pgms_.numpy(), rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(one.predict(Xte), three.predict(Xte))


@pytest.mark.parametrize("c", [1, 2, 3])
def test_cpgm_and_rcpgm_give_the_same_scores(data, c):
    """The c-PGM and the Rc-PGM are the same classifier (Theorem 3): the class
    scores agree to rounding, and so do the labels."""
    X, y, Xte = data
    cpgm = _cpgm(n_copies=c, tol=1e-10).fit(X, y)
    rcpgm = _rcpgm(n_copies=c, tol=1e-10).fit(X, y)
    np.testing.assert_allclose(
        cpgm.predict_proba(Xte), rcpgm.predict_proba(Xte), rtol=0, atol=1e-9
    )
    np.testing.assert_array_equal(cpgm.predict(Xte), rcpgm.predict(Xte))
