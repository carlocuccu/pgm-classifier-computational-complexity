"""The command line of the project.

    pgm data fetch | check | sources
    pgm bench a | b | all | plan | selftest | replot
    pgm paper numbers | tables
    pgm diag povm
    pgm select

Two things about this module are deliberate and easy to undo by accident.

It pins the BLAS and OpenMP thread count *before* importing anything that
imports numpy, because BLAS reads that setting at load time. Every heavy import
therefore happens inside the command functions, not at the top of the file.

And it stays thin: it parses arguments and calls into the package. Nothing here
decides anything the library does not already know how to do.
"""

from __future__ import annotations

import argparse
import sys

from pgm_complexity.threads import pin_threads

# Before numpy exists anywhere in the process.
N_THREADS = pin_threads()


# ---------------------------------------------------------------------------
# pgm data
# ---------------------------------------------------------------------------
def _data_fetch(args) -> int:
    from pathlib import Path

    from pgm_complexity import DATA_DIR
    from pgm_complexity.data import commands

    outdir = Path(args.outdir).resolve() if args.outdir else DATA_DIR
    names = [] if args.only_skin else (args.datasets or list(commands.ALL_SOURCES))
    unknown = [n for n in names if n not in commands.ALL_SOURCES]
    if unknown:
        raise SystemExit(
            f"unknown dataset(s): {', '.join(unknown)}; "
            f"available: {', '.join(commands.ALL_SOURCES)}"
        )
    want_skin = not args.skip_skin and (args.only_skin or args.datasets is None)
    return commands.fetch(outdir, names, want_skin, args.force)


def _data_check(args) -> int:
    from pathlib import Path

    from pgm_complexity import DATA_DIR
    from pgm_complexity.data import commands

    outdir = Path(args.outdir).resolve() if args.outdir else DATA_DIR
    names = args.datasets or list(commands.ALL_SOURCES)
    return commands.check(outdir, names, want_skin=args.datasets is None)


def _data_sources(args) -> int:
    from pgm_complexity.data import commands

    return commands.sources()


# ---------------------------------------------------------------------------
# pgm bench
# ---------------------------------------------------------------------------
def _largest_class_fraction(name):
    """Share of the largest class in a dataset, or None if its file is absent
    (the plan then takes the upper bound 1)."""
    import numpy as np

    from pgm_complexity.bench.io import load_dataset

    try:
        _, y = load_dataset(name)
    except FileNotFoundError:
        return None
    return float(np.max(np.unique(y, return_counts=True)[1]) / len(y))


def _bench(args) -> int:
    import json
    from pathlib import Path

    from pgm_complexity import OUT_DIR
    from pgm_complexity.bench.io import env_info

    outdir = Path(args.outdir).resolve() if args.outdir else OUT_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[env] {json.dumps(env_info())}")

    if args.what == "replot":
        from pgm_complexity.figures import replot_B
        from pgm_complexity.sweep import componentB_dirs

        runs = componentB_dirs(outdir)
        if not runs:
            raise SystemExit(f"no Component B run in {outdir}; run `pgm bench b`.")
        for path in runs.values():
            replot_B(path, combined=args.combined)
        return 0

    if args.what == "plan":
        from pgm_complexity.config import SWEEPS
        from pgm_complexity.sweep import format_plan, plan_records

        for name in args.sweep_datasets or list(SWEEPS):
            plan = plan_records(
                name,
                args.copies,
                args.nmax,
                args.sweep,
                class_fraction=_largest_class_fraction(name),
            )
            print(format_plan(plan) + "\n")
        return 0

    if args.what == "selftest":
        from pgm_complexity.bench.selftest import selftest

        selftest(args)
        return 0

    from pgm_complexity.bench.components import component_A, component_B

    if args.what in ("a", "all"):
        component_A(args)
    if args.what in ("b", "all"):
        component_B(args)
    return 0


# ---------------------------------------------------------------------------
# pgm paper
# ---------------------------------------------------------------------------
def _paper(args) -> int:
    from pathlib import Path

    from pgm_complexity import OUT_DIR
    from pgm_complexity.paper import component_a_report, component_b_report, load

    results = Path(args.results).resolve() if args.results else OUT_DIR
    if not (results / "componentA.csv").exists():
        raise SystemExit(
            f"no deposited run in {results}: run `pgm bench all` first, "
            "or point --results at one."
        )
    a, a_meta, b_runs = load(results)
    component_a_report(a, a_meta)
    component_b_report(b_runs)
    return 0


def _paper_tables(args) -> int:
    from pathlib import Path

    from pgm_complexity.paper import load_selection, selection_report
    from pgm_complexity.selection import SELECTION_DIR

    results = Path(args.results).resolve() if args.results else SELECTION_DIR
    if not (results / "selection_sweep.csv").exists():
        raise SystemExit(
            f"no selection run in {results}: run `pgm select` first, "
            "or point --results at one."
        )
    selection_report(*load_selection(results))
    return 0


# ---------------------------------------------------------------------------
# pgm diag
# ---------------------------------------------------------------------------
def _diag_povm(args) -> int:
    from pathlib import Path

    from pgm_complexity.diagnostics import povm_table

    outdir = Path(args.outdir).resolve() if args.outdir else None
    povm_table(
        args.datasets,
        args.copies,
        seed=args.seed,
        mem_limit_gb=args.mem_limit_gb,
        outdir=outdir,
    )
    return 0


# ---------------------------------------------------------------------------
# pgm select
# ---------------------------------------------------------------------------
def _select(args) -> int:
    from pathlib import Path

    from pgm_complexity.selection import selection_table

    outdir = Path(args.outdir).resolve() if args.outdir else None
    selection_table(
        args.datasets,
        args.copies,
        folds=args.folds,
        repeats=args.repeats,
        seed=args.seed,
        outdir=outdir,
    )
    return 0


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pgm",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="group", required=True)

    # -- data ---------------------------------------------------------------
    data = sub.add_parser("data", help="download and verify the datasets")
    data_sub = data.add_subparsers(dest="action", required=True)

    fetch = data_sub.add_parser(
        "fetch", help="download every dataset and rebuild it byte for byte"
    )
    fetch.add_argument("--outdir", default=None, help="default: datasets/")
    fetch.add_argument("--datasets", nargs="+", default=None)
    fetch.add_argument("--skip-skin", action="store_true")
    fetch.add_argument("--only-skin", action="store_true")
    fetch.add_argument("--force", action="store_true")
    fetch.set_defaults(func=_data_fetch)

    check = data_sub.add_parser(
        "check", help="verify the files on disk against their digests, offline"
    )
    check.add_argument("--outdir", default=None)
    check.add_argument("--datasets", nargs="+", default=None)
    check.set_defaults(func=_data_check)

    sources = data_sub.add_parser(
        "sources", help="print the source and licence of every file"
    )
    sources.set_defaults(func=_data_sources)

    # -- bench --------------------------------------------------------------
    from pgm_complexity.config import DATASETS, DEFAULT_A, SWEEPS

    bench = sub.add_parser("bench", help="run the measurements")
    bench.add_argument(
        "what",
        choices=["a", "b", "all", "plan", "selftest", "replot"],
        help="a: per-dataset timings · b: the crossover sweep · "
        "plan: the grids of the sweep and where each threshold falls, "
        "without measuring · "
        "selftest: the pipeline with numpy stand-ins · "
        "replot: redraw Figure 4 from the deposited run",
    )
    bench.add_argument("--reps", type=int, default=5)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--threads", type=int, default=1)
    bench.add_argument(
        "--datasets", nargs="+", default=DEFAULT_A, choices=sorted(DATASETS)
    )
    bench.add_argument(
        "--include-cpgm",
        action="store_true",
        help="also run the explicit c-PGM where d_enc^c is small",
    )
    bench.add_argument("--cpgm-dim-limit", type=int, default=4100)
    bench.add_argument(
        "--mem-limit-gb",
        type=float,
        default=8.0,
        help="Component A: skip, with [skip], a dataset whose estimated Rc-PGM "
        "peak exceeds this many GB; it does not cap the memory used. "
        "The deposited run used 500",
    )
    bench.add_argument(
        "--sweep-datasets",
        nargs="+",
        default=None,
        choices=list(SWEEPS),
        help="datasets of the Component B sweep; default: all of them",
    )
    bench.add_argument(
        "--nmax",
        type=int,
        default=None,
        help="largest N of the sweep; default: that of each dataset",
    )
    bench.add_argument(
        "--combined",
        action="store_true",
        help="replot: draw only the one-page figure with every copy number "
        "(componentB_crossover_all), leaving the per-c figures as they are",
    )
    bench.add_argument(
        "--sweep",
        nargs="+",
        type=int,
        default=None,
        help="grid of the sweep, cut at the largest N of each dataset",
    )
    bench.add_argument(
        "--copies",
        nargs="+",
        type=int,
        default=None,
        metavar="C",
        help="copy numbers of the Component B sweep, for every dataset; "
        "default: those of each dataset",
    )
    bench.add_argument(
        "--selection",
        default=None,
        help="copy numbers of Component A; default: results_selection/selection.csv",
    )
    bench.add_argument("--outdir", default=None, help="default: results_benchmark/")
    bench.set_defaults(func=_bench)

    # -- paper --------------------------------------------------------------
    paper = sub.add_parser("paper", help="derive the quoted figures from a run")
    paper_sub = paper.add_subparsers(dest="action", required=True)
    numbers = paper_sub.add_parser(
        "numbers", help="every figure the empirical section quotes"
    )
    numbers.add_argument("--results", default=None, help="default: results_benchmark/")
    numbers.set_defaults(func=_paper)
    tables = paper_sub.add_parser(
        "tables",
        help="LaTeX rows of Table 7 and of the copy-number sweep, from `pgm select`",
    )
    tables.add_argument("--results", default=None, help="default: results_selection/")
    tables.set_defaults(func=_paper_tables)

    # -- diag ---------------------------------------------------------------
    diag = sub.add_parser("diag", help="numerical diagnostics of the estimators")
    diag_sub = diag.add_subparsers(dest="action", required=True)
    povm = diag_sub.add_parser(
        "povm",
        help="completeness and positivity of the truncated PGM, per dataset and c",
    )
    povm.add_argument(
        "--datasets", nargs="+", default=sorted(DATASETS), choices=sorted(DATASETS)
    )
    povm.add_argument(
        "--copies", nargs="+", type=int, default=list(range(1, 10)), metavar="C"
    )
    povm.add_argument("--seed", type=int, default=42)
    povm.add_argument(
        "--mem-limit-gb",
        type=float,
        default=8.0,
        help="skip, with [skip], a (dataset, c) whose estimated peak exceeds "
        "this many GB; it does not cap the memory used. The deposited run used 500",
    )
    povm.add_argument("--outdir", default=None, help="default: results_diagnostics/")
    povm.set_defaults(func=_diag_povm)

    # -- select -------------------------------------------------------------
    select = sub.add_parser(
        "select",
        help="choose c by cross-validation on the training set (Table 7, App. B)",
    )
    select.add_argument(
        "--datasets", nargs="+", default=sorted(DATASETS), choices=sorted(DATASETS)
    )
    select.add_argument(
        "--copies", nargs="+", type=int, default=list(range(1, 10)), metavar="C"
    )
    select.add_argument("--folds", type=int, default=5)
    select.add_argument("--repeats", type=int, default=10)
    select.add_argument(
        "--seed", type=int, default=42, help="seed of the train/test split"
    )
    select.add_argument("--outdir", default=None, help="default: results_selection/")
    select.set_defaults(func=_select)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
