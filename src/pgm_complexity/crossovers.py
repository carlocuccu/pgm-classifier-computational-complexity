"""Empirical crossovers of Component B, set against the theoretical thresholds.

Three pairs of realizations are compared: the dense k-PGM and the Rc-PGM, the
dense k-PGM and the k-PGM with explicit features (both with a theoretical
threshold), and the k-PGM with explicit features and the Rc-PGM (measured
only). For every copy number and every measured quantity, the empirical
crossover is the training-set size N at which the first realization of the
pair becomes more expensive than the second and stays so up to the end of the
sweep. It is located by linear
interpolation of log(cost_k-PGM / cost_Rc-PGM) in log N between the two sizes
that bracket the last change of sign. The ratio empirical / theoretical is the
implementation constant the thresholds leave out.

Nothing here is read off a figure: the table is recomputed from the CSV of a
run, so it can be checked and regenerated.
"""

from __future__ import annotations

import math

# Measured quantity, label, threshold key it is compared with.
METRICS = (
    ("fit_mean", "training time", "tr_time_thr"),
    ("fit_rss_peak", "training memory (peak RSS)", "tr_mem_thr"),
    ("pred_mean", "prediction time", "pred_thr"),
    ("model_bytes", "stored model", "model_thr"),
)

BELOW = "before the grid (k-PGM costlier at every N)"
ABOVE = "beyond the grid (k-PGM cheaper at the largest N)"
CROSSED = "crossed"

# The dense k-PGM against the k-PGM with explicit features: the same measured
# quantities, with the thresholds of the feat_* keys of `thresholds()`.
DENSE_FEATURES_METRICS = (
    ("fit_mean", "training time", "feat_tr_thr"),
    ("fit_rss_peak", "training memory (peak RSS)", "feat_mem_thr"),
    ("pred_mean", "prediction time", "feat_pred_thr"),
    ("model_bytes", "stored model", "feat_model_thr"),
)
DENSE_FEATURES_BELOW = (
    "before the grid (dense k-PGM costlier than the explicit features at every N)"
)
DENSE_FEATURES_ABOVE = (
    "beyond the grid (dense k-PGM cheaper than the explicit features at the largest N)"
)

# The three pairs, as named in the summary of a sweep over several datasets.
PAIR_DENSE_RC = "dense k-PGM / Rc-PGM"
PAIR_DENSE_FEATURES = "dense k-PGM / explicit features"
PAIR_FEATURES_RC = "explicit features / Rc-PGM"

# The same statuses for the k-PGM with explicit features against the Rc-PGM.
FEATURES_BELOW = "before the grid (k-PGM with explicit features costlier at every N)"
FEATURES_ABOVE = (
    "beyond the grid (k-PGM with explicit features cheaper at the largest N)"
)


def empirical_crossover(N, cost_k, cost_r, below=BELOW, above=ABOVE):
    """(N*, status) for two cost series sampled at the sizes ``N``.

    Costs are floored at 1e-12 before taking logarithms, so that a zero
    reading (a peak RSS below the sampling resolution) does not break the
    interpolation. ``below`` and ``above`` are the statuses returned when the
    first series is the more expensive at every N, or the cheaper at the
    largest N.
    """
    pts = sorted(zip(N, cost_k, cost_r, strict=True))
    xs = [math.log(p[0]) for p in pts]
    diff = [math.log(max(k, 1e-12)) - math.log(max(r, 1e-12)) for _, k, r in pts]
    if diff[-1] < 0:
        return None, above
    if all(v >= 0 for v in diff):
        return None, below
    i = max(j for j in range(len(diff)) if diff[j] < 0)
    t = -diff[i] / (diff[i + 1] - diff[i])
    return math.exp(xs[i] + t * (xs[i + 1] - xs[i])), CROSSED


def crossover_table(rows, thresholds_by_c):
    """One record per copy number and measured quantity.

    ``rows`` are the cells of Component B as mappings (method, N, c and the
    measured fields); ``thresholds_by_c`` maps c to the output of
    ``thresholds()`` for that copy number.
    """
    out = []
    for c in sorted(thresholds_by_c):
        thr = thresholds_by_c[c]
        cells = [r for r in rows if int(float(r["c"])) == c]
        k = sorted((r for r in cells if r["method"] == "kpgm"), key=_n)
        r = sorted((r for r in cells if r["method"] == "rcpgm"), key=_n)
        if not k or not r:
            continue
        N = [_n(x) for x in k]
        for field, label, key in METRICS:
            emp, status = empirical_crossover(
                N, [float(x[field]) for x in k], [float(x[field]) for x in r]
            )
            # Runs up to v1.1.0 record a single prediction threshold, used
            # there for the stored model as well.
            theo = float(thr[key] if key in thr else thr["pred_thr"])
            record = {
                "c": c,
                "dsym": thr["dsym"],
                "quantity": label,
                "theoretical": theo,
                "empirical": emp,
                "status": status,
                "ratio": emp / theo if emp is not None else None,
            }
            if key == "tr_mem_thr" and "tr_mem_thr_impl" in thr:
                # The peak of the implementation, which never holds the
                # densities (runs from v1.2.1).
                record["theoretical_impl"] = float(thr["tr_mem_thr_impl"])
            out.append(record)
    return out


def dense_features_crossover_table(rows, thresholds_by_c):
    """Crossovers of the dense k-PGM and the k-PGM with explicit features.

    One record per copy number and measured quantity: the training-set size
    at which the dense k-PGM becomes more expensive than the k-PGM with
    explicit features, against the threshold of the cost model (N = d_sym in
    training time and memory). Runs up to v1.1.0 record no such threshold;
    their records carry None.
    """
    out = []
    for c in sorted(thresholds_by_c):
        thr = thresholds_by_c[c]
        cells = [r for r in rows if int(float(r["c"])) == c]
        k = sorted((r for r in cells if r["method"] == "kpgm"), key=_n)
        f = sorted((r for r in cells if r["method"] == "kpgm_features"), key=_n)
        if not k or not f:
            continue
        N = [_n(x) for x in k]
        for field, label, key in DENSE_FEATURES_METRICS:
            emp, status = empirical_crossover(
                N,
                [float(x[field]) for x in k],
                [float(x[field]) for x in f],
                below=DENSE_FEATURES_BELOW,
                above=DENSE_FEATURES_ABOVE,
            )
            theo = float(thr[key]) if key in thr else None
            out.append(
                {
                    "c": c,
                    "dsym": thr["dsym"],
                    "quantity": label,
                    "theoretical": theo,
                    "empirical": emp,
                    "status": status,
                    "ratio": emp / theo if emp is not None and theo else None,
                }
            )
    return out


def fixed_cost_crossover_table(rows, thresholds_by_c):
    """Training-time crossover of the dense k-PGM and the k-PGM with explicit
    features, once the part of the latter's fit that does not depend on N is
    set aside. An estimate, not a measurement.

    The fit of the k-PGM with explicit features begins by building the
    d_sym-dimensional feature map, at a cost that does not grow with N; the
    cost model counts only the terms in N. That part is approximated by the
    excess of its training time over that of the dense k-PGM at the smallest N
    of the sweep, where the N-dependent work of both is negligible, and
    subtracted from every training time of the k-PGM with explicit features.
    The crossover of the two series is then located as in
    ``empirical_crossover`` and divided by d_sym, the threshold of the cost
    model. At small d_sym the two series start equal and the dense k-PGM is
    the costlier from the second size on, so the estimate falls before the
    grid and says nothing.
    """
    out = []
    for c in sorted(thresholds_by_c):
        thr = thresholds_by_c[c]
        cells = [r for r in rows if int(float(r["c"])) == c]
        k = sorted((r for r in cells if r["method"] == "kpgm"), key=_n)
        f = sorted((r for r in cells if r["method"] == "kpgm_features"), key=_n)
        if not k or not f:
            continue
        N = [_n(x) for x in k]
        tk = [float(x["fit_mean"]) for x in k]
        tf = [float(x["fit_mean"]) for x in f]
        fixed = tf[0] - tk[0]
        emp, status = empirical_crossover(
            N,
            tk,
            [t - fixed for t in tf],
            below=DENSE_FEATURES_BELOW,
            above=DENSE_FEATURES_ABOVE,
        )
        ds = thr["dsym"]
        out.append(
            {
                "c": c,
                "dsym": ds,
                "fixed": fixed,
                "empirical": emp,
                "status": status,
                "ratio": emp / ds if emp is not None else None,
            }
        )
    return out


def format_fixed_cost_table(records) -> str:
    lines = [
        f"{'c':>2} {'d_sym':>5}{'fixed part (s)':>16}{'N*':>10}{'N*/d_sym':>10}  note"
    ]
    for rec in records:
        emp = f"{rec['empirical']:.0f}" if rec["empirical"] is not None else "-"
        ratio = f"{rec['ratio']:.2f}" if rec["ratio"] is not None else "-"
        note = "" if rec["status"] == CROSSED else rec["status"]
        lines.append(
            f"{rec['c']:>2} {rec['dsym']:>5}{rec['fixed']:>16.4g}{emp:>10}{ratio:>10}  {note}"
        )
    return "\n".join(lines)


def summary_records(dataset, d_raw, l, tables):
    """The crossover tables of one dataset, flattened for the summary of a
    sweep over several datasets. ``d_raw`` is the number of features, before
    the encoding adds one (d = d_raw + 1 in the manuscript).

    ``tables`` maps each pair name to the records of its table; the records
    of the pair without a threshold get None in the theoretical columns.
    """
    out = []
    for pair, records in tables.items():
        for rec in records:
            out.append(
                {
                    "dataset": dataset,
                    "d_raw": d_raw,
                    "l": l,
                    "c": rec["c"],
                    "dsym": rec["dsym"],
                    "pair": pair,
                    "quantity": rec["quantity"],
                    "theoretical": rec.get("theoretical"),
                    "empirical": rec["empirical"],
                    "status": rec["status"],
                    "ratio": rec.get("ratio"),
                }
            )
    return out


SUMMARY_FIELDS = [
    "dataset",
    "d_raw",
    "l",
    "c",
    "dsym",
    "pair",
    "quantity",
    "theoretical",
    "empirical",
    "status",
    "ratio",
]


def format_summary(records, quantity="training time") -> str:
    """One line per dataset and copy number: the crossover of ``quantity``
    for the three pairs, with the ratio to the threshold where there is one."""

    def cell(rec):
        if rec is None:
            return "-"
        if rec["empirical"] is None:
            return "before" if rec["status"].startswith("before") else "beyond"
        text = f"{rec['empirical']:.0f}"
        if rec.get("ratio") is not None:
            text += f" ({rec['ratio']:.2f})"
        return text

    pairs = (PAIR_DENSE_RC, PAIR_DENSE_FEATURES, PAIR_FEATURES_RC)
    lines = [
        f"{'dataset':<11}{'d_raw':>6}{'l':>4}{'c':>3}{'d_sym':>7}  "
        + "".join(f"{p:>34}" for p in pairs)
    ]
    keys = sorted(
        {(r["dataset"], r["c"]) for r in records},
        key=lambda k: ([r["dataset"] for r in records].index(k[0]), k[1]),
    )
    for name, c in keys:
        mine = [r for r in records if r["dataset"] == name and r["c"] == c]
        first = mine[0]
        by_pair = {
            p: next(
                (r for r in mine if r["pair"] == p and r["quantity"] == quantity), None
            )
            for p in pairs
        }
        lines.append(
            f"{name:<11}{first['d_raw']:>6}{first['l']:>4}{c:>3}{first['dsym']:>7}  "
            + "".join(f"{cell(by_pair[p]):>34}" for p in pairs)
        )
    return "\n".join(lines)


def features_crossover_table(rows):
    """Crossovers of the k-PGM with explicit features and the Rc-PGM.

    One record per copy number and measured quantity: the training-set size at
    which the k-PGM with explicit features becomes more expensive than the
    Rc-PGM and stays so up to the end of the sweep. The two realizations work
    on the same d_sym-dimensional features and their costs are of the same
    order; whether such a size exists depends on the constants of the two
    numerical routes, so there is no theoretical threshold to set it against.
    """
    from pgm_complexity.thresholds import dsym_of

    out = []
    for c in sorted({int(float(r["c"])) for r in rows}):
        cells = [r for r in rows if int(float(r["c"])) == c]
        f = sorted((r for r in cells if r["method"] == "kpgm_features"), key=_n)
        r = sorted((r for r in cells if r["method"] == "rcpgm"), key=_n)
        if not f or not r:
            continue
        N = [_n(x) for x in f]
        dsym = dsym_of(int(float(f[0]["d"])), c)
        for field, label, _key in METRICS:
            emp, status = empirical_crossover(
                N,
                [float(x[field]) for x in f],
                [float(x[field]) for x in r],
                below=FEATURES_BELOW,
                above=FEATURES_ABOVE,
            )
            out.append(
                {"c": c, "dsym": dsym, "quantity": label, "empirical": emp,
                 "status": status}
            )  # fmt: skip
    return out


# The Rc-PGM with prediction by projection (runs from v1.2.2) against the
# other three realizations. Against the dense k-PGM its prediction time and
# stored model have the thresholds of the k-PGM with explicit features, which
# predicts and stores the same way; the other quantities are measured only.
PROJECTION_PAIRS = (
    ("kpgm", "dense k-PGM / Rc-PGM with projection"),
    ("rcpgm", "Rc-PGM / Rc-PGM with projection"),
    ("kpgm_features", "explicit features / Rc-PGM with projection"),
)
PROJECTION_THRESHOLDS = {"pred_mean": "feat_pred_thr", "model_bytes": "feat_model_thr"}


def projection_crossover_table(rows, thresholds_by_c):
    """Crossovers of each realization against the Rc-PGM with prediction by
    projection: the training-set size at which the first realization of the
    pair becomes more expensive and stays so up to the end of the sweep."""
    out = []
    for c in sorted(thresholds_by_c):
        thr = thresholds_by_c[c]
        cells = [r for r in rows if int(float(r["c"])) == c]
        p = sorted((r for r in cells if r["method"] == "rcpgm_proj"), key=_n)
        if not p:
            continue
        for method, pair in PROJECTION_PAIRS:
            a = sorted((r for r in cells if r["method"] == method), key=_n)
            if not a:
                continue
            N = [_n(x) for x in a]
            for field, label, _key in METRICS:
                emp, status = empirical_crossover(
                    N,
                    [float(x[field]) for x in a],
                    [float(x[field]) for x in p],
                    below=f"before the grid ({pair.split(' / ')[0]} costlier at every N)",
                    above=f"beyond the grid ({pair.split(' / ')[0]} cheaper at the largest N)",
                )
                key = PROJECTION_THRESHOLDS.get(field) if method == "kpgm" else None
                theo = float(thr[key]) if key and key in thr else None
                out.append(
                    {"c": c, "dsym": thr["dsym"], "pair": pair, "quantity": label,
                     "theoretical": theo, "empirical": emp, "status": status,
                     "ratio": emp / theo if emp is not None and theo else None}
                )  # fmt: skip
    return out


def format_features_table(records) -> str:
    lines = [f"{'c':>2} {'d_sym':>5}  {'quantity':<27}{'empirical':>12}  note"]
    for rec in records:
        emp = f"{rec['empirical']:.0f}" if rec["empirical"] is not None else "-"
        note = "" if rec["status"] == CROSSED else rec["status"]
        lines.append(
            f"{rec['c']:>2} {rec['dsym']:>5}  {rec['quantity']:<27}{emp:>12}  {note}"
        )
    return "\n".join(lines)


def format_dense_features_table(records) -> str:
    lines = [
        f"{'c':>2} {'d_sym':>5}  {'quantity':<27}{'theoretical':>12}"
        f"{'empirical':>12}{'ratio':>8}  note"
    ]
    for rec in records:
        theo = f"{rec['theoretical']:.0f}" if rec["theoretical"] is not None else "-"
        emp = f"{rec['empirical']:.0f}" if rec["empirical"] is not None else "-"
        ratio = f"{rec['ratio']:.2f}" if rec["ratio"] is not None else "-"
        note = "" if rec["status"] == CROSSED else rec["status"]
        lines.append(
            f"{rec['c']:>2} {rec['dsym']:>5}  {rec['quantity']:<27}"
            f"{theo:>12}{emp:>12}{ratio:>8}  {note}"
        )
    return "\n".join(lines)


def format_table(records) -> str:
    lines = [
        f"{'c':>2} {'d_sym':>5}  {'quantity':<27}{'theoretical':>12}"
        f"{'empirical':>12}{'ratio':>8}  note"
    ]
    for rec in records:
        emp = f"{rec['empirical']:.0f}" if rec["empirical"] is not None else "-"
        ratio = f"{rec['ratio']:.2f}" if rec["ratio"] is not None else "-"
        note = "" if rec["status"] == CROSSED else rec["status"]
        if "theoretical_impl" in rec:
            extra = f"implementation peak: {rec['theoretical_impl']:.0f}"
            note = f"{note}; {extra}" if note else extra
        lines.append(
            f"{rec['c']:>2} {rec['dsym']:>5}  {rec['quantity']:<27}"
            f"{rec['theoretical']:>12.0f}{emp:>12}{ratio:>8}  {note}"
        )
    return "\n".join(lines)


def _n(row) -> int:
    return int(float(row["N"]))
