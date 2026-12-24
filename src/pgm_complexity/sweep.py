"""The grid of the Component B sweep, for any dataset, and where it is written.

A dataset enters the sweep through one entry of `config.SWEEPS` (its copy
numbers and, if wanted, the largest N) and the declaration of its file in
`data/specs.py`; nothing else depends on which dataset it is. The grid is cut
from `config.BASE_SWEEP` at the largest N the dataset allows, and
`plan_records` says, before anything is measured, where each theoretical
threshold falls with respect to that grid.
"""

from __future__ import annotations

from pathlib import Path

from pgm_complexity.config import BASE_SWEEP, SWEEP_CAP, SWEEP_TEST, SWEEPS


def _spec(name: str) -> dict:
    from pgm_complexity.data.specs import SKIN, SWEEP_SOURCES

    if name == "skin":
        return SKIN
    if name in SWEEP_SOURCES:
        return SWEEP_SOURCES[name]
    raise SystemExit(f"{name}: not a dataset of the sweep ({', '.join(SWEEPS)})")


def shape(name: str) -> tuple[int, int, int]:
    """(rows, raw features, classes) of a sweep dataset, from its declaration."""
    spec = _spec(name)
    return spec["n_rows"], spec["n_features"], spec["n_classes"]


def sweep_grid(pool: int, nmax=None, base=None) -> list[int]:
    """The training-set sizes of a sweep.

    The points of ``base`` (default `BASE_SWEEP`) up to the largest N, which is
    ``nmax`` if given and otherwise the ``pool`` of samples left after the
    test set, capped at `SWEEP_CAP`; never more than the pool. When the largest
    N exceeds the last point kept by more than 10 per cent, it is added as the
    last point, so that the sweep reaches the end of what the dataset allows.
    """
    base = sorted(BASE_SWEEP if base is None else base)
    top = min(pool, SWEEP_CAP if nmax is None else nmax)
    grid = [n for n in base if n <= top]
    if not grid or top > 1.1 * grid[-1]:
        grid.append(top)
    return grid


def settings(name: str, copies=None, nmax=None, sweep=None, pool=None) -> dict:
    """Copy numbers and grid of a dataset: those of `SWEEPS`, unless given.

    ``pool`` is the number of training samples available; by default the rows
    of the dataset minus the test set.
    """
    conf = SWEEPS.get(name, {})
    if pool is None:
        pool = shape(name)[0] - SWEEP_TEST
    nmax = conf.get("nmax") if nmax is None else nmax
    return {
        "copies": list(copies or conf.get("copies") or []),
        "grid": sweep_grid(pool, nmax, sweep),
        "pool": pool,
    }


def componentB_dirs(results: Path) -> dict[str, Path]:
    """The directory of each dataset of a Component B run.

    From v1.2.0 every dataset has its own directory, ``componentB/<name>``.
    Runs up to v1.1.0 swept Skin Segmentation only and wrote its files at the
    top of ``results``.
    """
    root = results / "componentB"
    if root.is_dir():
        found = {p.name: p for p in root.iterdir() if (p / "componentB.csv").exists()}
        order = [n for n in SWEEPS if n in found] + sorted(set(found) - set(SWEEPS))
        return {n: found[n] for n in order}
    if (results / "componentB.csv").exists():
        return {"skin": results}
    return {}


# Where each theoretical threshold is compared, for `pgm bench plan`: the pair
# of realizations, the quantity and the key of `thresholds()`.
PLAN_ROWS = (
    ("dense k-PGM / Rc-PGM", "training time", "tr_time_thr"),
    ("dense k-PGM / Rc-PGM", "training memory (implementation)", "tr_mem_thr_impl"),
    ("dense k-PGM / Rc-PGM", "prediction time", "pred_thr"),
    ("dense k-PGM / Rc-PGM", "stored model", "model_thr"),
    ("dense k-PGM / explicit features", "training time", "feat_tr_thr"),
    ("dense k-PGM / explicit features", "training memory", "feat_mem_thr"),
    ("dense k-PGM / explicit features", "prediction time", "feat_pred_thr"),
    ("dense k-PGM / explicit features", "stored model", "feat_model_thr"),
)


def where(value: float, grid: list[int]) -> str:
    if value < grid[0]:
        return "before the grid"
    if value > grid[-1]:
        return "beyond the grid"
    return "inside"


def plan_records(name: str, copies=None, nmax=None, sweep=None, class_fraction=None):
    """Theoretical thresholds of a sweep, set against its grid, and the
    estimated memory at its largest N. Nothing is measured.

    The thresholds are evaluated at the largest N of the grid with the
    largest possible rank, min(N, d_sym); ``class_fraction`` is the share of
    the largest class (default 1, an upper bound), which enters the estimated
    peak of the Rc-PGM through the copy of that class.
    """
    from pgm_complexity.thresholds import dsym_of, rcpgm_fit_peak_bytes, thresholds

    rows, d_raw, l = shape(name)
    conf = settings(name, copies, nmax, sweep)
    grid, top = conf["grid"], conf["grid"][-1]
    pi = 1.0 if class_fraction is None else class_fraction
    out = []
    for c in conf["copies"]:
        ds = dsym_of(d_raw, c)
        thr = thresholds(top, d_raw, c, l)
        out.append(
            {
                "dataset": name,
                "c": c,
                "dsym": ds,
                "grid": grid,
                "thresholds": [
                    (pair, quantity, float(thr[key]), where(thr[key], grid))
                    for pair, quantity, key in PLAN_ROWS
                ],
                "rcpgm_peak_gb": rcpgm_fit_peak_bytes(top, int(pi * top), l, ds) / 1e9,
                "nxn_gb": 8 * top**2 / 1e9,
            }
        )
    return {
        "dataset": name,
        "rows": rows,
        "d": d_raw,
        "l": l,
        "class_fraction": class_fraction,
        **conf,
        "c": out,
    }


def format_plan(plan) -> str:
    lines = [
        f"{plan['dataset']}: {plan['rows']} rows, d = {plan['d']}, l = {plan['l']}; "
        f"test set {SWEEP_TEST}, {plan['pool']} samples left",
        "  grid: " + ", ".join(str(n) for n in plan["grid"]),
    ]
    if plan["class_fraction"] is None:
        lines.append("  (dataset file absent: largest class taken as all of N)")
    for rec in plan["c"]:
        lines.append(
            f"  c = {rec['c']}, d_sym = {rec['dsym']}: at N = {rec['grid'][-1]}, "
            f"Rc-PGM fit peak about {rec['rcpgm_peak_gb']:.2f} GB, "
            f"one N x N matrix {rec['nxn_gb']:.2f} GB"
        )
        for pair, quantity, value, place in rec["thresholds"]:
            lines.append(f"    {pair:<33}{quantity:<29}{value:>12.0f}  {place}")
    return "\n".join(lines)
