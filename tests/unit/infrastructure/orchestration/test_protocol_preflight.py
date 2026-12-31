"""SPEC-LIFECYCLE-001 F4, F8: campaign protocol refusals over a green characterization of today."""

import itertools

import pytest

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.data.splits.few_shot import FewShotError
from spectramr.infrastructure.orchestration.protocol_preflight import (
    LPFTProtocolError,
    refuse_lpft_without_plain_baseline,
)

pytestmark = pytest.mark.unit


def _arm(name, **extra):
    return {"name": name, "config": f"{name}.yaml", **extra}


def _group(name, *arms, depends_on=()):
    return {"name": name, "depends_on": list(depends_on), "experiments": list(arms)}


def _lpft(with_baseline: bool, plain_source=("pre", "p"), declared=True, plain_role="baseline"):
    pair = {"lp_arm": "lp_arm", "plain_baseline_arm": "ft_plain"} if declared else None
    ft = [
        _arm("ft", checkpoint_from={"stage": "lp", "experiment": "lp_arm"}, **({"lpft": pair} if pair else {}))
    ]
    if with_baseline:
        ft.append(
            _arm("ft_plain", role=plain_role, checkpoint_from={"stage": plain_source[0], "experiment": plain_source[1]})
        )
    return CampaignConfigSchema.model_validate(
        {
            "name": "c",
            "execution": "sequential",
            "stage_groups": [
                _group("pre", _arm("p")),
                _group(
                    "lp",
                    _arm("lp_arm", checkpoint_from={"stage": "pre", "experiment": "p"}),
                    depends_on=["pre"],
                ),
                _group("ft", *ft, depends_on=["lp"]),
            ],
        }
    )


def _few_shot(seeds=(0, 1, 2), ns=(1, 5, 20), overrides=None):
    return CampaignConfigSchema.model_validate(
        {
            "name": "c",
            "execution": "array",
            "experiments": [_arm("a")],
            "ablation_axes": [
                {"config_path": "data.split.few_shot.seed", "values": list(seeds)},
                {"config_path": "data.split.few_shot.num_subjects", "values": list(ns)},
            ],
            "config_overrides": overrides or {},
        }
    )


# --- green: accepted today ------------------------------------------------------------------


def test_an_lpft_pair_with_no_plain_baseline_is_accepted_today():
    assert [g.name for g in _lpft(with_baseline=False).stage_groups] == ["pre", "lp", "ft"]


def test_a_two_seed_few_shot_sweep_beside_a_subject_cap_is_accepted_today():
    c = _few_shot(seeds=(0, 1), overrides={"data.split.max_train_subjects": 4})
    assert len(c.ablation_axes) == 2 and c.config_overrides["data.split.max_train_subjects"] == 4


def test_the_errors_are_value_errors():
    assert issubclass(LPFTProtocolError, ValueError) and issubclass(FewShotError, ValueError)


# --- plants: F4 -----------------------------------------------------------------------------


def test_an_lpft_pair_without_a_plain_baseline_is_refused():
    with pytest.raises(LPFTProtocolError, match="plain_baseline_arm 'ft_plain' is not an enabled arm"):
        refuse_lpft_without_plain_baseline(_lpft(with_baseline=False))


def test_an_lpft_pair_with_a_plain_baseline_passes():
    refuse_lpft_without_plain_baseline(_lpft(with_baseline=True))


def test_the_pair_is_declared_never_inferred_from_stage_group_names():
    refuse_lpft_without_plain_baseline(_lpft(with_baseline=False, declared=False))


def test_a_plain_baseline_from_another_source_or_not_a_baseline_is_refused():
    with pytest.raises(LPFTProtocolError, match="same checkpoint"):
        refuse_lpft_without_plain_baseline(_lpft(with_baseline=True, plain_source=("lp", "lp_arm")))
    with pytest.raises(LPFTProtocolError, match="role: baseline"):
        refuse_lpft_without_plain_baseline(_lpft(with_baseline=True, plain_role="variant"))


def _crate_few_shot(records, n, seed):
    """The crate draw on ``records`` alone: the oracle for the selected subjects."""
    from spectramr_io import split_records

    ids = [r["subject_id"].casefold() for r in records]
    empty = {"kind": "pre_split", "by": "indices", "val": [], "test": []}
    train, _, _, selected, _ = split_records({"subject_id": ids}, empty, 0, {"few_shot": (n, seed)})
    return [records[i] for i in train], list(selected)


def test_the_n1_subset_of_n5_holds_across_the_arms_of_one_campaign():
    pool = [{"subject_id": f"sub{i:02d}", "primary_path": f"sub{i:02d}.h5"} for i in range(24)]
    c = _few_shot()
    seeds = next(a.values for a in c.ablation_axes if a.config_path.endswith("seed"))
    for seed in seeds:
        arm_pools = {n: pool[n:] + pool[:n] for n in (1, 5)}  # each arm sees its own input order
        one = set(_crate_few_shot(arm_pools[1], 1, seed)[1])
        five = set(_crate_few_shot(arm_pools[5], 5, seed)[1])
        assert one <= five, (seed, one, five)
    assert len(list(itertools.product(seeds, (1, 5)))) == 6
