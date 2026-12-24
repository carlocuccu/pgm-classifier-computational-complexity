"""Cost proxies and advantage conditions of the PGM classifiers.

Every quantity here is a cost proxy under unit-cost arithmetic: the number of
elementary operations or stored scalars of a phase, written as the sum of the
leading terms of its steps, with multiplicative constants set to one. A term
is dropped only if another term of the same sum is at least as large for every
admissible value of the parameters. The same rule is used for every
realization, so that every comparison is between sums. Memory is a peak: its
proxy is the sum of the quantities held at the same time. N is the training-set
size, l the number of classes, d the encoded dimension (raw features + 1 for
the amplitude encoding), d_sym = C(d + c - 1, c) the dimension of the
symmetric subspace and r the retained numerical rank of K (equivalently of
sigma).

Three realizations of the same classifier are compared:

* ``rcpgm``          the reduced primal (Rc-PGM);
* ``kpgm``           the dense dual (k-PGM as in Cruzeiro et al.): it forms
                     the N x N Gram matrix and diagonalizes it;
* ``kpgm_features``  the thin SVD of W^{1/2} Y, Y the N x d_sym feature
                     matrix, with prediction by projection (solver='features').

The advantage conditions of the paper compare ``rcpgm`` with ``kpgm``. Each
holds beyond a single threshold. With unit constants the thresholds below are
exact for the proxies; with the constants of an actual implementation the
uniqueness of the threshold and its order of growth are unchanged, its value
is not. They are therefore estimates, set against the measured crossovers. No
measurement enters here, which is why the tables are reproducible on any
machine.
"""

from __future__ import annotations

from math import comb, sqrt


def dsym_of(d_raw: int, c: int, encoded: bool = True) -> int:
    d_enc = d_raw + 1 if encoded else d_raw
    return comb(d_enc + c - 1, c)


def cost_proxies(N, d, dsym, l, r=None):
    """Proxies of the three realizations, as sums of the leading terms.

    Training time. Rc-PGM: the reduction (N d d_sym), the densities and
    centroids (N d_sym^2) and the operators E_i (l d_sym^3). Dense k-PGM: the
    Gram matrix (d N^2) and its eigendecomposition (N^3). k-PGM with explicit
    features: the feature matrix (N d d_sym) and its thin SVD
    (N d_sym min(N, d_sym)); the class matrices M_j (N r^2) are dominated.

    Training memory. The input data (N d) are common to every realization and
    are not counted. Rc-PGM, two accountings: ``train_mem_batched``, all N
    densities at once (N d_sym^2), held together with the reduced vectors they
    are formed from (N d_sym) and the l centroids (l d_sym^2);
    ``train_mem_impl``, the peak of the implementation, which forms the sum of
    the densities of each class as one matrix product A_j^T A_j, A_j the
    reduced vectors of the class, and so never holds the densities
    themselves: the reduced vectors (N d_sym) and the l centroids and
    operators (l d_sym^2). The copy of the largest class (n_max d_sym) is
    dominated by the reduced vectors and is not counted. Dense
    k-PGM: the N x N matrix (N^2). k-PGM with explicit features: the feature
    matrix and its factors (N d_sym) and the l class matrices M_j (l r^2),
    which the fit builds and the stored model keeps.

    Prediction (per test sample) and stored model. Rc-PGM: reduction of the
    test sample (d d_sym) and the l quadratic forms (l d_sym^2); model
    l d_sym^2. Dense k-PGM: kernel vector and low-rank product, N (d + r), and
    the same for the model (training vectors and eigenvectors). k-PGM with
    explicit features: features (d d_sym), projection (r d_sym) and the l
    quadratic forms (l r^2); model V_r and the M_j, d_sym r + l r^2.
    """
    r = min(N, dsym) if r is None else r
    return {
        "rcpgm": {
            "train_time": N * d * dsym + N * dsym**2 + l * dsym**3,
            "train_mem_batched": N * dsym**2 + N * dsym + l * dsym**2,
            "train_mem_impl": N * dsym + l * dsym**2,
            "pred_time": d * dsym + l * dsym**2,
            "pred_mem": l * dsym**2,
        },
        "kpgm": {
            "train_time": d * N**2 + N**3,
            "train_mem": N**2,
            "pred_time": N * (d + r),
            "pred_mem": N * (d + r),
        },
        "kpgm_features": {
            "train_time": N * d * dsym + N * dsym * min(N, dsym),
            "train_mem": N * dsym + l * r**2,
            "pred_time": d * dsym + r * dsym + l * r**2,
            "pred_mem": dsym * r + l * r**2,
        },
    }


def rcpgm_fit_peak_bytes(n, n_max, l, dsym):
    """Peak memory of an Rc-PGM fit, in bytes (float64): the reduced vectors
    (n d_sym), the copy of the largest class (n_max d_sym), and the l
    centroids, the l operators and about five d_sym x d_sym transients.

    Used to decide which configurations exceed --mem-limit-gb. Up to v1.2.0
    the fit formed the densities of a class one by one, and the peak had a
    further n_max d_sym^2 (car at c = 9: about 196 GB, ecoli at c = 9: about
    132 GB, in the runs of v1.1.0-rc1 and v1.2.0-rc1); since v1.2.1 the sum
    of the densities of a class is one matrix product.
    """
    return 8 * ((2 * l + 5) * dsym**2 + (n + n_max) * dsym)


def _quadratic_threshold(b, q):
    """Positive root of N^2 - b N - q = 0, q > 0: N^2 > b N + q iff N > root."""
    return (b + sqrt(b * b + 4 * q)) / 2


def _cubic_threshold(delta, l):
    """Positive root a* of a^3 + delta a^2 - (1 + delta) a - l, 0 < delta <= 1.

    With N = a d_sym and d = delta d_sym, the training-time proxy of the dense
    k-PGM minus that of the Rc-PGM is d_sym^3 times this cubic. Its
    coefficients have signs (+, +, -, -), so by Descartes' rule it has exactly
    one positive root, below which it is negative and above which it is
    positive. For l >= 2 the root lies in (max(1, (l/2)^(1/3)), (2 l)^(1/3));
    it is found by bisection on that bracket.
    """

    def g(a):
        return a**3 + delta * a**2 - (1 + delta) * a - l

    lo, hi = 1.0, max(2.0, (2 * l) ** (1 / 3))
    while g(hi) <= 0:  # not reached for l >= 2; kept for safety
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if g(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-15 * hi:
            break
    return hi


def thresholds(N, d_raw, c, l, r_g=None):
    """Thresholds N* above which the Rc-PGM is cheaper than the dense k-PGM.

    Each condition compares the sums of ``cost_proxies`` and holds if and only
    if N > N*.

    ``tr_time_thr``: N* = a* d_sym, a* the positive root of
    a^3 + delta a^2 - (1 + delta) a - l with delta = d / d_sym
    (``_cubic_threshold``). Its order is l^(1/3) d_sym.

    ``tr_mem_thr``: batched accounting, N^2 > N d_sym^2 + N d_sym + l d_sym^2,
    so N* = d_sym^2 + d_sym + l - O(l / d_sym). ``tr_mem_thr_impl``: peak of
    the implementation, which never holds the densities,
    N^2 > N d_sym + l d_sym^2, so N* = d_sym (1 + sqrt(1 + 4 l)) / 2.

    ``pred_thr``: prediction time, N (d + r) > d d_sym + l d_sym^2.
    ``model_thr``: stored model, N (d + r) > l d_sym^2, a count of scalars.
    r_g defaults to min(N, d_sym), the largest possible rank.

    The ``feat_*`` keys are the thresholds above which the k-PGM with explicit
    features is cheaper than the dense k-PGM. ``feat_tr_thr``: training time,
    N > d_sym. ``feat_mem_thr``: training memory, N^2 > N d_sym + l r^2, i.e.
    N > q(d_sym, l r^2); at full rank, d_sym (1 + sqrt(1 + 4 l)) / 2, and
    never for N <= d_sym. ``feat_pred_thr``: prediction
    time, N (d + r) > d d_sym + r d_sym + l r^2, i.e.
    N > d_sym + l r^2 / (d + r). ``feat_model_thr``: stored model,
    N (d + r) > d_sym r + l r^2.
    """
    d = d_raw + 1
    ds = dsym_of(d_raw, c)
    r = r_g if r_g is not None else min(N, ds)
    return {
        "dsym": ds,
        "tr_time_thr": _cubic_threshold(d / ds, l) * ds,
        "tr_mem_thr": _quadratic_threshold(ds**2 + ds, l * ds**2),
        "tr_mem_thr_impl": _quadratic_threshold(ds, l * ds**2),
        "pred_thr": (d * ds + l * ds**2) / (d + r),
        "model_thr": l * ds**2 / (d + r),
        "feat_tr_thr": float(ds),
        "feat_mem_thr": _quadratic_threshold(ds, l * r**2),
        "feat_pred_thr": ds + l * r**2 / (d + r),
        "feat_model_thr": (ds * r + l * r**2) / (d + r),
    }


_PAIRS = {
    "train_time": ("train_time", "train_time"),
    "train_mem_batched": ("train_mem_batched", "train_mem"),
    "train_mem_impl": ("train_mem_impl", "train_mem"),
    "pred_time": ("pred_time", "pred_time"),
    "pred_mem": ("pred_mem", "pred_mem"),
}


def crossover(metric, d_raw, c, l, other="kpgm", r_g=None, n_max=10**9):
    """Smallest N at which the Rc-PGM proxy is strictly below the other one.

    A direct search over the proxies of ``cost_proxies``, used to check the
    closed-form thresholds. ``r_g`` None means min(N, d_sym) at each N. Returns
    None if no N <= n_max qualifies. The search is a bisection: it relies on
    the advantage, once gained, being kept for larger N, which holds because
    each condition has a single threshold (see ``thresholds``).
    """
    d = d_raw + 1
    ds = dsym_of(d_raw, c)
    mine, theirs = _PAIRS[metric]

    def wins(N):
        p = cost_proxies(N, d, ds, l, r=r_g)
        return p["rcpgm"][mine] < p[other][theirs]

    if not wins(n_max):
        return None
    lo, hi = 0, n_max  # wins(hi) holds; find the smallest such N
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if wins(mid):
            hi = mid
        else:
            lo = mid
    return hi
