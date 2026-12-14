"""The grid of the Component B sweep, for any dataset.

The grid is cut from the same base for every dataset, at the largest N the
dataset allows; the plan says where each threshold falls before anything is
measured; and the reports find the run of every dataset, in the layout of
v1.2.0 or in the single-dataset layout of the earlier runs.
"""

from __future__ import annotations

import pytest

from pgm_complexity.config import BASE_SWEEP, SWEEP_CAP, SWEEP_TEST, SWEEPS
from pgm_complexity.sweep import (
    componentB_dirs,
    format_plan,
    plan_records,
    settings,
    shape,
    sweep_grid,
    where,
)


def test_the_grid_is_the_base_cut_at_the_largest_n():
    assert sweep_grid(243_057, nmax=8000) == BASE_SWEEP[: BASE_SWEEP.index(8000) + 1]
    # Capped at SWEEP_CAP when the dataset has more samples.
    assert sweep_grid(17_020)[-1] == SWEEP_CAP == 16_000
    assert sweep_grid(18_000) == BASE_SWEEP


def test_the_end_of_a_small_pool_is_added_to_the_grid():
    # 8992 samples: 8000 is kept and 8992, 12 per cent above it, is added.
    assert sweep_grid(8992)[-2:] == [8000, 8992]
    # 8500 is within 10 per cent of 8000: the grid stops at 8000.
    assert sweep_grid(8500)[-1] == 8000
    # Never beyond the pool, whatever nmax says.
    assert sweep_grid(300, nmax=10_000)[-1] == 300


def test_an_explicit_grid_is_cut_the_same_way():
    assert sweep_grid(240, nmax=160, base=[160, 40, 80]) == [40, 80, 160]


def test_every_sweep_dataset_is_declared_and_has_its_copy_numbers():
    assert list(SWEEPS) == ["skin", "magic", "pendigits", "letter"]
    assert shape("skin") == (245_057, 3, 2)
    assert shape("magic") == (19_020, 10, 2)
    assert shape("pendigits") == (10_992, 16, 10)
    assert shape("letter") == (20_000, 16, 26)
    for name, conf in SWEEPS.items():
        assert conf["copies"] == sorted(conf["copies"]) and conf["copies"][0] >= 2
        assert settings(name)["pool"] == shape(name)[0] - SWEEP_TEST
    with pytest.raises(SystemExit):
        shape("iris")


def test_settings_follow_the_dataset_unless_overridden():
    skin = settings("skin")
    assert skin["copies"] == [2, 3, 4, 5, 6, 7] and skin["grid"][-1] == 8000
    assert settings("pendigits")["grid"][-1] == 10_992 - SWEEP_TEST
    over = settings("letter", copies=[4], nmax=1000)
    assert over["copies"] == [4] and over["grid"][-1] == 1000


def test_the_training_time_threshold_falls_inside_every_grid():
    """The copy numbers of SWEEPS are chosen so: the threshold the reviewer
    asked to validate can be crossed within the sweep of every dataset."""
    for name in SWEEPS:
        plan = plan_records(name)
        for rec in plan["c"]:
            places = {(p, q): w for p, q, _, w in rec["thresholds"]}
            assert places[("dense k-PGM / Rc-PGM", "training time")] in (
                "inside",
                "before the grid",  # Skin at c = 2: about 15 < 25
            ), (name, rec["c"])
            assert (
                places[("dense k-PGM / explicit features", "training time and memory")]
                != "beyond the grid"
            ), (name, rec["c"])


def test_plan_places_and_text():
    assert where(10, [25, 100]) == "before the grid"
    assert where(50, [25, 100]) == "inside"
    assert where(1000, [25, 100]) == "beyond the grid"
    plan = plan_records("letter", class_fraction=0.04)
    assert [rec["dsym"] for rec in plan["c"]] == [153, 969]
    text = format_plan(plan)
    assert text.startswith("letter: 20000 rows, d = 16, l = 26")
    assert "dense k-PGM / explicit features" in text
    assert "largest class taken" not in text
    assert "largest class taken" in format_plan(plan_records("letter"))


def test_runs_are_found_in_both_layouts(tmp_path):
    assert componentB_dirs(tmp_path) == {}
    # Up to v1.1.0: Skin Segmentation only, at the top of the results.
    (tmp_path / "componentB.csv").write_text("")
    assert componentB_dirs(tmp_path) == {"skin": tmp_path}
    # From v1.2.0: one directory per dataset, in the order of SWEEPS.
    for name in ("letter", "skin", "magic"):
        (tmp_path / "componentB" / name).mkdir(parents=True)
        (tmp_path / "componentB" / name / "componentB.csv").write_text("")
    (tmp_path / "componentB" / "empty").mkdir()
    assert list(componentB_dirs(tmp_path)) == ["skin", "magic", "letter"]
