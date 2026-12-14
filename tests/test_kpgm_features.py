"""The explicit-feature realization of the k-PGM (solver='features').

Let Y (N x d_sym) be the feature matrix of the homogeneous polynomial kernel
of degree c, so that G^c = Y Y^T. Then K = W^{1/2} G^c W^{1/2} factors as
(W^{1/2} Y)(W^{1/2} Y)^T, and the thin SVD W^{1/2} Y = U S V^T gives the
nonzero spectrum of K without forming the N x N matrix. With the singular
vectors retained by `tol`, the PGM element of class j is E_j = V_r M_j V_r^T,
M_j = U_{r,j}^T U_{r,j}, and a test state z is scored as p^T M_j p with
p = V_r^T y(z): prediction does not use the training samples.
The checks: same spectrum, same retained rank, same scores and labels as the
dense solver, the c-PGM and the Rc-PGM, also with a truncated spectrum and
with N < d_sym; a stored model that holds no training data and whose size
does not depend on N.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytestmark = pytest.mark.torch

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    centres = np.array([[1.0, 0.2, -0.3], [-0.6, 0.9, 0.1], [0.2, -0.8, 0.7]])
    sizes = [60, 35, 25]
    X = np.vstack(
        [c + 0.5 * rng.normal(size=(n, 3)) for c, n in zip(centres, sizes, strict=True)]
    )
    y = np.repeat([0, 1, 2], sizes)
    Xte = rng.normal(size=(30, 3))
    return X, y, Xte


def _kpgm(**kw):
    from qunica.classifiers.KPGMC_Low_Rank import KPGM

    return KPGM(encoding="amplit", **kw)


def _scores(model, X):
    return model._scores(model.X_prime_func(X, X.shape[0]))


@pytest.mark.parametrize("c", [1, 2, 3, 4])
def test_feature_matrix_gives_the_gram_matrix(data, c):
    X, y, _ = data
    m = _kpgm(n_copies=c).fit(X, y)
    Y = m._symmetric_features(m.X_prime_train)
    assert Y.shape == (len(X), math.comb(4 + c - 1, c))
    G = (m.X_prime_train @ m.X_prime_train.T) ** c
    np.testing.assert_allclose((Y @ Y.T).numpy(), G.numpy(), rtol=0, atol=1e-13)


@pytest.mark.parametrize("c", [1, 2, 3, 4])
@pytest.mark.parametrize("class_weight", [None, "balanced"])
def test_same_classifier_as_the_dense_solver(data, c, class_weight):
    X, y, Xte = data
    dense = _kpgm(n_copies=c, tol=1e-10, class_weight=class_weight).fit(X, y)
    feat = _kpgm(
        n_copies=c, tol=1e-10, class_weight=class_weight, solver="features"
    ).fit(X, y)

    nonzero = np.sort(dense.lam.numpy())[::-1][: feat.lam.shape[0]]
    np.testing.assert_allclose(
        np.sort(feat.lam.numpy())[::-1], nonzero, rtol=1e-9, atol=1e-14
    )
    assert feat.lam_inv_sqrt.shape[0] == dense.lam_inv_sqrt.shape[0]
    np.testing.assert_allclose(
        _scores(feat, Xte), _scores(dense, Xte), rtol=1e-8, atol=1e-12
    )
    np.testing.assert_array_equal(feat.predict(Xte), dense.predict(Xte))


@pytest.mark.parametrize("c", [2, 3])
@pytest.mark.parametrize("class_weight", [None, "balanced"])
def test_same_scores_as_the_rcpgm(data, c, class_weight):
    from qunica.classifiers.PGMHQC_gpu_cpu_dtype_Reduced_Low_Rank import (
        PGMHQC_gpu_cpu_dtype as RcPGM,
    )

    X, y, Xte = data
    feat = _kpgm(
        n_copies=c, tol=1e-12, class_weight=class_weight, solver="features"
    ).fit(X, y)
    rc = RcPGM(n_copies=c, encoding="amplit", tol=1e-12, class_weight=class_weight)
    rc.fit(X, y)
    assert rc.rank_sigma_ == rc.pgms_.shape[-1], "full-rank sigma: no kernel term"
    np.testing.assert_allclose(
        _scores(feat, Xte), rc.predict_proba(Xte), rtol=1e-8, atol=1e-12
    )


@pytest.mark.parametrize("c", [2, 3])
@pytest.mark.parametrize("class_weight", [None, "balanced"])
def test_same_scores_as_the_cpgm(data, c, class_weight):
    from qunica.classifiers.PGMHQC_gpu_cpu_dtype import PGMHQC_gpu_cpu_dtype as CPGM

    X, y, Xte = data
    feat = _kpgm(
        n_copies=c, tol=1e-12, class_weight=class_weight, solver="features"
    ).fit(X, y)
    full = CPGM(n_copies=c, encoding="amplit", tol=1e-12, class_weight=class_weight)
    full.fit(X, y)
    np.testing.assert_allclose(
        _scores(feat, Xte), full.predict_proba(Xte), rtol=1e-8, atol=1e-12
    )


@pytest.mark.parametrize(("c", "tol"), [(3, 1e-3), (3, 1e-2), (6, 1e-3), (6, 1e-2)])
def test_truncated_spectrum_and_fewer_samples_than_features(data, c, tol):
    """A threshold that discards part of the spectrum, and, at c = 6, N = 30
    below d_sym = 84: the projection keeps the directions the dense solver
    keeps and gives the same scores."""
    X, y, Xte = data
    idx = np.r_[0:10, 60:70, 95:105]
    dense = _kpgm(n_copies=c, tol=tol).fit(X[idx], y[idx])
    feat = _kpgm(n_copies=c, tol=tol, solver="features").fit(X[idx], y[idx])
    r = dense.lam_inv_sqrt.shape[0]
    assert r < min(len(idx), math.comb(4 + c - 1, c)), "some directions discarded"
    assert feat.V_.shape == (math.comb(4 + c - 1, c), r)
    np.testing.assert_allclose(
        _scores(feat, Xte), _scores(dense, Xte), rtol=1e-8, atol=1e-12
    )
    np.testing.assert_array_equal(feat.predict(Xte), dense.predict(Xte))


def test_the_class_elements_resolve_the_identity_on_the_support(data):
    """sum_j M_j = U_r^T U_r = I_r, i.e. sum_j E_j is the projector onto the
    retained support of sigma."""
    X, y, _ = data
    m = _kpgm(n_copies=3, tol=1e-10, solver="features").fit(X, y)
    r = m.V_.shape[1]
    assert m.M_.shape == (3, r, r)
    np.testing.assert_allclose(m.M_.sum(dim=0).numpy(), np.eye(r), atol=1e-12)


def test_the_model_holds_no_training_data(data):
    X, y, _ = data
    n = len(X)
    m = _kpgm(n_copies=2, solver="features").fit(X, y)
    assert m.X_prime_train is None and m.y_train is None and m.E is None
    assert m.sample_weight_ is None
    for name, value in vars(m).items():
        if hasattr(value, "shape"):
            assert n not in tuple(value.shape), f"{name} has shape {tuple(value.shape)}"


def test_the_model_size_does_not_depend_on_n(data):
    """d_sym = 10 at c = 2: at N = 60 and N = 120 the retained rank is 10 and
    the stored model is the same size."""
    from pgm_complexity.bench.measure import model_bytes

    X, y, _ = data
    idx = np.r_[0:20, 60:80, 95:115]
    small = _kpgm(n_copies=2, tol=1e-10, solver="features").fit(X[idx], y[idx])
    large = _kpgm(n_copies=2, tol=1e-10, solver="features").fit(X, y)
    assert small.V_.shape == large.V_.shape == (10, 10)
    assert model_bytes(small) == model_bytes(large)


@pytest.mark.parametrize(("c", "expected"), [(2, "features"), (6, "dense")])
def test_auto_picks_the_smaller_side(data, c, expected):
    """d_enc = 4: d_sym = 10 at c = 2, below N = 120, so 'features'; d_sym = 84
    at c = 6, above the N = 60 of the subset, so 'dense'."""
    X, y, _ = data
    idx = np.r_[0:20, 60:80, 95:115] if expected == "dense" else np.arange(len(y))
    m = _kpgm(n_copies=c, solver="auto").fit(X[idx], y[idx])
    assert m.solver_ == expected


def test_unknown_solver_is_rejected(data):
    X, y, _ = data
    with pytest.raises(ValueError, match="solver"):
        _kpgm(n_copies=2, solver="lanczos").fit(X, y)
