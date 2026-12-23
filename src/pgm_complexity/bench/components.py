"""Component A and Component B, the two experiments of the empirical section."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pgm_complexity import OUT_DIR
from pgm_complexity.bench.estimators import get_classifiers, rc_preprocessing_time
from pgm_complexity.bench.io import (
    env_info,
    load_dataset,
    stratified_split,
    stratified_subsample,
    write_rows,
)
from pgm_complexity.bench.measure import measure
from pgm_complexity.config import SWEEP_TEST, SWEEPS
from pgm_complexity.crossovers import (
    SUMMARY_FIELDS,
    crossover_table,
    dense_features_crossover_table,
    features_crossover_table,
    format_dense_features_table,
    format_features_table,
    format_summary,
    format_table,
    projection_crossover_table,
)
from pgm_complexity.figures import plot_B
from pgm_complexity.sweep import settings
from pgm_complexity.thresholds import dsym_of, rcpgm_fit_peak_bytes, thresholds


def _outdir(args) -> Path:
    out = Path(args.outdir).resolve() if getattr(args, "outdir", None) else OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    return out


def _relative(path: Path) -> str:
    """A path relative to the repository root when it lies inside it, so that
    the metadata of a run does not record the machine it ran on."""
    from pgm_complexity import ROOT

    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _copy_numbers(args):
    """The copy number of each dataset, as chosen by `pgm select`."""
    from pgm_complexity.selection import SELECTION_DIR, selected_copies

    path = (
        Path(args.selection).resolve()
        if getattr(args, "selection", None)
        else SELECTION_DIR / "selection.csv"
    )
    if not path.exists():
        raise SystemExit(
            f"{path} not found: Component A runs at the copy numbers chosen by "
            "`pgm select`; run it first, or point --selection at its output."
        )
    chosen = selected_copies(path)
    missing = [name for name in args.datasets if name not in chosen]
    if missing:
        raise SystemExit(f"{path} has no copy number for: {', '.join(missing)}")
    return chosen, path


def component_A(args):
    outdir = _outdir(args)
    chosen, selection_path = _copy_numbers(args)
    factories = get_classifiers(include_cpgm=args.include_cpgm)
    rows, meta = [], []
    for name in args.datasets:
        c = chosen[name]
        X, y = load_dataset(name)
        tr, te = stratified_split(y, 0.2, args.seed)
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        info = thresholds(len(tr), X.shape[1], c, len(np.unique(y)))
        ds = info["dsym"]

        # Rc-PGM fit peak: reduced vectors, the largest class, l operators.
        n_max = int(np.max(np.unique(ytr, return_counts=True)[1]))
        est_bytes = rcpgm_fit_peak_bytes(len(tr), n_max, len(np.unique(y)), ds)
        if est_bytes > args.mem_limit_gb * 1e9:
            print(
                f"[skip] {name}: estimated Rc-PGM footprint "
                f"{est_bytes / 1e9:.1f} GB > --mem-limit-gb {args.mem_limit_gb}"
            )
            continue

        print(
            f"\n=== {name}: N={len(tr)}, d={X.shape[1]}, c={c}, "
            f"l={len(np.unique(y))}, dsym={ds} ==="
        )
        preds = {}
        methods = ["kpgm", "kpgm_features", "rcpgm", "rcpgm_proj"]
        for method in methods + (["cpgm"] if args.include_cpgm else []):
            if method == "cpgm" and (X.shape[1] + 1) ** c > args.cpgm_dim_limit:
                print(f"  [skip] c-PGM: d_enc^c = {(X.shape[1] + 1) ** c} too large")
                continue
            cell, holder = measure(
                method, factories[method], c, Xtr, ytr, Xte, yte, name, args.reps
            )
            preds[method] = holder["yhat"]
            if method == "kpgm":
                rank = _rank(method, holder["est"])
            print(
                f"  {method:13s} fit {cell.fit_mean * 1e3:9.2f} ± {cell.fit_std * 1e3:7.2f} ms | "
                f"pred {cell.pred_mean * 1e3:8.2f} ± {cell.pred_std * 1e3:6.2f} ms | "
                f"peak ΔRSS fit {cell.fit_rss_peak / 1e6:8.1f} MB | "
                f"model {cell.model_bytes / 1e6:8.1f} MB | acc {cell.accuracy:.3f}"
            )
            rows.append(cell)

        # Thresholds with the rank retained by the fit, as in Table 7 and
        # Component B.
        info = thresholds(len(tr), X.shape[1], c, len(np.unique(y)), r_g=rank)

        # Rc-PGM preprocessing, timed standalone
        (tb, sb), (tm, sm) = rc_preprocessing_time(
            factories["rcpgm"], Xtr, c, args.reps
        )
        print(
            f"  rcpgm  preprocessing: basis+factors {tb * 1e3:.2f} ± {sb * 1e3:.2f} ms | "
            f"encode+map {tm * 1e3:.2f} ± {sm * 1e3:.2f} ms"
        )

        # Equivalence check
        if "kpgm" in preds and "rcpgm" in preds:
            agree = float(np.mean(preds["kpgm"] == preds["rcpgm"]))
            if agree == 1.0:
                status = "OK (identical)"
            elif agree > 0.99:
                status = (
                    "near-identical; with a shared threshold the residual "
                    "mismatches can only come from rounding at eigenvalues "
                    "within machine precision of the threshold, or from ties"
                )
            else:
                status = "CHECK: large disagreement, the timings are not comparable"
            print(
                f"  equivalence k-PGM vs Rc-PGM: argmax agreement {agree:.4f}  [{status}]"
            )
            entry = {"dataset": name, "argmax_agreement": agree}
            if "kpgm_features" in preds:
                # The k-PGM with explicit features is the same classifier too.
                entry["argmax_agreement_features"] = float(
                    np.mean(preds["kpgm_features"] == preds["rcpgm"])
                )
                print(
                    "  equivalence k-PGM with explicit features vs Rc-PGM: "
                    f"argmax agreement {entry['argmax_agreement_features']:.4f}"
                )
            if "rcpgm_proj" in preds:
                entry["argmax_agreement_projection"] = float(
                    np.mean(preds["rcpgm_proj"] == preds["rcpgm"])
                )
                print(
                    "  equivalence Rc-PGM with prediction by projection vs Rc-PGM: "
                    f"argmax agreement {entry['argmax_agreement_projection']:.4f}"
                )
            meta.append(
                {
                    **entry,
                    "rc_prep_basis_s": tb,
                    "rc_prep_map_s": tm,
                    "rank": rank,
                    **info,
                }
            )

    write_rows(outdir / "componentA.csv", rows)
    (outdir / "componentA_meta.json").write_text(
        json.dumps(
            {
                "env": env_info(),
                "copy_numbers_from": _relative(selection_path),
                "meta": meta,
            },
            indent=2,
        )
    )
    print(f"\n[A] results -> {outdir / 'componentA.csv'}")


def _rank(method, est) -> int:
    """Retained rank of a fitted model: r_{G^c} for the k-PGM, the rank of
    sigma for the Rc-PGM (the same number, by the shared threshold)."""
    if method in ("rcpgm", "rcpgm_proj"):
        return int(est.rank_sigma_)
    return int(est.lam_inv_sqrt.shape[0])


def component_B(args):
    """The sweep over N, at several copy numbers, on every dataset of
    ``args.sweep_datasets`` (default: all those of `config.SWEEPS`), for the
    dense k-PGM, the k-PGM with explicit features and the Rc-PGM; then the
    empirical crossovers of the three pairs, against the thresholds where the
    cost model gives one.

    Each dataset is written to ``componentB/<name>/``. The crossovers are
    gathered in ``componentB/componentB_summary.csv`` from every dataset
    directory present, not only those of this invocation, so that a sweep run
    one dataset at a time, or resumed, ends with the same summary.
    """
    from pgm_complexity.paper import b_summary, load_b_runs

    outdir = _outdir(args)
    root = outdir / "componentB"
    names = list(getattr(args, "sweep_datasets", None) or SWEEPS)
    for name in names:
        _sweep(name, args, root / name)
    summary = b_summary(load_b_runs(outdir))

    with open(root / "componentB_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(summary)
    print(f"\n[B] summary -> {root / 'componentB_summary.csv'}")
    print("\n[B] training-time crossovers (ratio to the threshold in brackets):")
    print(format_summary(summary))


def _write_table(path: Path, fields, records) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def _sweep(name, args, outdir: Path):
    """The sweep of one dataset, written to ``outdir``."""
    outdir.mkdir(parents=True, exist_ok=True)
    factories = get_classifiers()
    X, y = load_dataset(name)
    d_raw, l = X.shape[1], len(np.unique(y))
    test = stratified_subsample(y, SWEEP_TEST, args.seed)
    mask = np.zeros(len(y), bool)
    mask[test] = True
    Xte, yte = X[mask], y[mask]
    Xpool, ypool = X[~mask], y[~mask]

    conf = settings(
        name,
        copies=getattr(args, "copies", None),
        nmax=getattr(args, "nmax", None),
        sweep=getattr(args, "sweep", None),
        pool=len(ypool),
    )
    copies, grid = conf["copies"], conf["grid"]
    # The same training sets at every copy number.
    subsets = {n: stratified_subsample(ypool, n, args.seed + n) for n in grid}
    methods = ("kpgm", "kpgm_features", "rcpgm", "rcpgm_proj")
    print(f"\n[B] {name}: d={d_raw}, l={l}, grid {grid}, copies {copies}")

    rows, ranks, infos = [], {}, {}
    for c in copies:
        print(f"\n[B] {name}: d={d_raw}, c={c}, l={l}, dsym={dsym_of(d_raw, c)}")
        ranks[c] = {}
        for n in grid:
            idx = subsets[n]
            Xtr, ytr = Xpool[idx], ypool[idx]
            print(f"--- {name}, c = {c}, N = {len(idx)} ---")
            for method in methods:
                cell, holder = measure(
                    method,
                    factories[method],
                    c,
                    Xtr,
                    ytr,
                    Xte,
                    yte,
                    f"{name}_N{len(idx)}",
                    args.reps,
                )
                if method == "kpgm":
                    ranks[c][len(idx)] = _rank(method, holder["est"])
                print(
                    f"  {method:13s} fit {cell.fit_mean:9.4f} ± {cell.fit_std:7.4f} s | "
                    f"pred {cell.pred_mean:8.4f} ± {cell.pred_std:6.4f} s | "
                    f"peak ΔRSS fit {cell.fit_rss_peak / 1e6:8.1f} MB | "
                    f"model {cell.model_bytes / 1e6:8.1f} MB | acc {cell.accuracy:.4f}"
                )
                rows.append(cell)

        # Thresholds at the largest N of the sweep, with the rank retained
        # there.
        n_last = len(subsets[grid[-1]])
        infos[c] = thresholds(n_last, d_raw, c, l, r_g=ranks[c][n_last])

    write_rows(outdir / "componentB.csv", rows)
    cells = [asdict(cell) for cell in rows]
    table = crossover_table(cells, infos)
    _write_table(
        outdir / "componentB_crossovers.csv",
        [
            "c",
            "dsym",
            "quantity",
            "theoretical",
            "theoretical_impl",
            "empirical",
            "status",
            "ratio",
        ],
        table,
    )
    dense_features = dense_features_crossover_table(cells, infos)
    _write_table(
        outdir / "componentB_crossovers_dense_features.csv",
        ["c", "dsym", "quantity", "theoretical", "empirical", "status", "ratio"],
        dense_features,
    )
    features_table = features_crossover_table(cells)
    _write_table(
        outdir / "componentB_crossovers_features.csv",
        ["c", "dsym", "quantity", "empirical", "status"],
        features_table,
    )
    projection_table = projection_crossover_table(cells, infos)
    if projection_table:
        _write_table(
            outdir / "componentB_crossovers_projection.csv",
            [
                "c",
                "dsym",
                "pair",
                "quantity",
                "theoretical",
                "empirical",
                "status",
                "ratio",
            ],
            projection_table,
        )
    (outdir / "componentB_meta.json").write_text(
        json.dumps(
            {
                "env": env_info(),
                "dataset": name,
                "d_raw": d_raw,
                "l": l,
                "copies": copies,
                "methods": list(methods),
                "thresholds": {str(c): info for c, info in infos.items()},
                "ranks": {
                    str(c): {str(n): r for n, r in rk.items()}
                    for c, rk in ranks.items()
                },
                "grid": grid,
                "pool": conf["pool"],
                "test_size": int(mask.sum()),
            },
            indent=2,
        )
    )
    print(f"\n[B] {name}: results -> {outdir / 'componentB.csv'}")
    print(f"\n[B] {name}: crossovers of the dense k-PGM and the Rc-PGM:")
    print(format_table(table))
    print(
        f"\n[B] {name}: crossovers of the dense k-PGM and the k-PGM with "
        "explicit features:"
    )
    print(format_dense_features_table(dense_features))
    print(
        f"\n[B] {name}: crossovers of the k-PGM with explicit features and the Rc-PGM:"
    )
    print(format_features_table(features_table))
    try:
        for c in copies:
            plot_B(
                [r for r in rows if r.c == c],
                infos[c],
                outdir,
                suffix=f"_c{c}",
                dataset=name,
            )
    except Exception as exc:  # matplotlib optional
        print(f"[B] plot skipped ({exc}); use componentB.csv")
