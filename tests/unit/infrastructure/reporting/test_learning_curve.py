"""SPEC-LIFECYCLE-001 F8: the few-shot learning curve over a synthetic metric table."""

import json

import numpy as np
import pandas as pd
import pytest

from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.reporting import tables
from spectramr.infrastructure.reporting.learning_curve import (
    N_COLUMN,
    SEED_COLUMN,
    TARGET_COLUMN,
    learning_curve,
    make,
    stamp_few_shot_columns,
)

pytestmark = pytest.mark.unit


def _frame():
    rows = []
    for target, bonus in (("siteA", 0.0), ("siteB", 1.0)):
        for n in (1, 5, 20):
            for seed in (0, 1, 2):
                rid = f"{target}_n{n}_s{seed}"
                for step, lift in ((1, -1.0), (2, 0.0)):  # the last step is the run's value
                    rows.append(
                        dict(run_id=rid, split="val", metric="psnr", step=step,
                             value=20 + bonus + np.log(n) + seed * 0.5 + lift,
                             **{TARGET_COLUMN: target, N_COLUMN: n, SEED_COLUMN: seed})
                    )  # fmt: skip
    return pd.DataFrame(rows)


def test_mean_and_spread_per_target_and_n_use_each_runs_last_value():
    out = learning_curve(_frame())
    row = out[(out[TARGET_COLUMN] == "siteB") & (out[N_COLUMN] == 5)].iloc[0]
    assert row["n_seeds"] == 3
    assert row["mean"] == pytest.approx(21 + np.log(5) + 0.5)
    assert row["std"] == pytest.approx(0.5)
    assert (row["min"], row["max"]) == pytest.approx((21 + np.log(5), 22 + np.log(5)))
    assert len(out) == 6


def test_one_seed_has_nan_spread_not_zero():
    out = learning_curve(_frame().query("few_shot_seed == 0"))
    assert out["std"].isna().all() and (out["n_seeds"] == 1).all()


def test_a_frame_without_the_columns_raises_and_make_skips_a_run_without_few_shot(tmp_path):
    bare = _frame().drop(columns=[N_COLUMN])
    assert make(bare, tmp_path) is None
    with pytest.raises(ValueError, match="few_shot_n"):
        learning_curve(bare)


def test_make_writes_the_triple_and_is_a_registered_table(tmp_path):
    assert "tab_few_shot_learning_curve" in tables.list_available()
    paths = tables.get("tab_few_shot_learning_curve")(_frame(), tmp_path)
    assert set(paths) == {"tex", "md", "csv"} and all(p.is_file() for p in paths.values())
    assert "siteB" in paths["md"].read_text()


def test_the_run_dir_stamp_reads_resolved_config_and_leaves_other_runs_alone(tmp_path):
    df = pd.DataFrame({"run_id": ["r"], "split": ["val"], "metric": ["psnr"], "value": [1.0]})
    assert stamp_few_shot_columns(df, tmp_path) is df  # no resolved_config.json
    (tmp_path / "resolved_config.json").write_text(
        json.dumps(
            {
                "data": {
                    "split": {"few_shot": {"num_subjects": 5, "seed": 2}, "train_sites": ["S", "T"]}
                }
            }
        )
    )
    out = stamp_few_shot_columns(df, tmp_path)
    assert out.iloc[0][[N_COLUMN, SEED_COLUMN, TARGET_COLUMN]].tolist() == [5, 2, "S+T"]
    (tmp_path / "resolved_config.json").write_text(json.dumps({"data": {"split": {}}}))
    assert stamp_few_shot_columns(df, tmp_path) is df


def test_a_run_recorded_before_the_rename_still_stamps_its_subject_count(tmp_path):
    df = pd.DataFrame({"run_id": ["r"], "split": ["val"], "metric": ["psnr"], "value": [1.0]})
    old = {"data": {"split": {"few_shot": {"n_subjects": 3, "seed": 1}}}}
    (tmp_path / "resolved_config.json").write_text(json.dumps(old))
    out = stamp_few_shot_columns(df, tmp_path)
    assert out.iloc[0][[N_COLUMN, SEED_COLUMN, TARGET_COLUMN]].tolist() == [3, 1, "all"]


def test_an_unset_seed_reads_the_derived_seed_from_provenance(tmp_path):
    df = pd.DataFrame({"run_id": ["r"], "split": ["val"], "metric": ["psnr"], "value": [1.0]})
    unset = {"data": {"split": {"few_shot": {"num_subjects": 3, "seed": None}}}}
    (tmp_path / "resolved_config.json").write_text(json.dumps(unset))
    with pytest.raises(ValueError, match="draw seed is unknown"):
        stamp_few_shot_columns(df, tmp_path)
    stamp = {"data_split": {"few_shot": {"seed": 987, "seed_origin": "derived"}}}
    (tmp_path / "provenance.json").write_text(json.dumps(stamp))
    out = stamp_few_shot_columns(df, tmp_path)
    assert out.iloc[0][[N_COLUMN, SEED_COLUMN, TARGET_COLUMN]].tolist() == [3, 987, "all"]


def test_an_unset_seed_without_provenance_is_rederived_from_the_resolved_config(tmp_path):
    df = pd.DataFrame({"run_id": ["r"], "split": ["val"], "metric": ["psnr"], "value": [1.0]})
    cfg = {
        "run": {"seed": 7, "seeds": {"split": 42}},
        "data": {"dataset_type": "kspace", "split": {"few_shot": {"num_subjects": 3, "seed": None}}},
    }
    (tmp_path / "resolved_config.json").write_text(json.dumps(cfg))
    out = stamp_few_shot_columns(df, tmp_path)
    assert out.iloc[0][SEED_COLUMN] == SeedPlan(master=7).few_shot_seed("kspace")
