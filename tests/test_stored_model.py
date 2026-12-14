"""What the fitted primal estimators (c-PGM, Rc-PGM) keep.

The Quantum Centroids rho_j enter sigma, the PGM elements and the bound, all
computed in `fit`; prediction uses only the PGM elements (or, for the
Helstrom measurement, the two projector sums). The fitted model therefore
keeps l operators of side D, D = d^c for the c-PGM and D = d_sym for the
Rc-PGM, and no centroids: its matrix memory is l D^2 numbers, the size the
cost model assigns to it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytestmark = pytest.mark.torch

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20261214)
    centres = np.array([[1.0, 0.2, -0.3], [-0.6, 0.9, 0.1], [0.2, -0.8, 0.7]])
    X = np.vstack([c + 0.4 * rng.normal(size=(30, 3)) for c in centres])
    y = np.repeat([0, 1, 2], 30)
    return X, y


def _estimator(name):
    if name == "cpgm":
        from qunica.classifiers.PGMHQC_gpu_cpu_dtype import PGMHQC_gpu_cpu_dtype
    else:
        from qunica.classifiers.PGMHQC_gpu_cpu_dtype_Reduced_Low_Rank import (
            PGMHQC_gpu_cpu_dtype,
        )
    return PGMHQC_gpu_cpu_dtype


def _side(name, d_enc, c):
    return d_enc**c if name == "cpgm" else math.comb(d_enc + c - 1, c)


def _matrix_bytes(model):
    """Bytes of the stored arrays with two or more dimensions."""
    total = 0
    for value in vars(model).values():
        if isinstance(value, torch.Tensor) and value.dim() >= 2:
            total += value.element_size() * value.nelement()
        elif isinstance(value, np.ndarray) and value.ndim >= 2:
            total += value.nbytes
    return total


@pytest.mark.parametrize("name", ["cpgm", "rcpgm"])
@pytest.mark.parametrize("c", [1, 2, 3])
def test_the_pgm_model_keeps_only_the_measurement(data, name, c):
    X, y = data
    model = _estimator(name)(n_copies=c, encoding="amplit").fit(X, y)
    D = _side(name, X.shape[1] + 1, c)

    assert not hasattr(model, "qcentroids_")
    assert tuple(model.pgms_.shape) == (3, D, D)
    assert _matrix_bytes(model) == 3 * D * D * model.pgms_.element_size()


@pytest.mark.parametrize("name", ["cpgm", "rcpgm"])
def test_the_bound_is_still_computed(data, name):
    """The PGM bound uses the centroids before they are released."""
    X, y = data
    model = _estimator(name)(n_copies=2, encoding="amplit").fit(X, y)
    assert 1.0 / 3.0 <= model.pgm_bound_ <= 1.0 + 1e-12
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-10)


@pytest.mark.parametrize("name", ["cpgm", "rcpgm"])
def test_the_helstrom_model_keeps_only_the_projector_sums(data, name):
    X, y = data
    binary = y < 2
    model = _estimator(name)(n_copies=2, encoding="amplit", measure="hels")
    model.fit(X[binary], y[binary])
    D = _side(name, X.shape[1] + 1, 2)

    assert not hasattr(model, "qcentroids_")
    assert tuple(model.proj_sums_.shape) == (2, D, D)
    assert 0.5 <= model.hels_bound_ <= 1.0 + 1e-12
    assert model.predict(X[binary]).shape == (int(binary.sum()),)
