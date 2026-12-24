"""``build_prepare``: the director resolves an unset few-shot seed from the SeedPlan."""

from unittest import mock

import pytest

from spectramr.config.schemas.data.split_domain import FewShotConfigSchema
from spectramr.config.schemas.enums import SplitRole
from spectramr.core.seeding import SeedPlan
from spectramr.data.index.manifest_loader import ManifestLoader
from spectramr.data.splits.site_split_apply import SiteSplitSink, partition_pre_split
from spectramr.infrastructure.builders.directors import build_prepare
from spectramr.infrastructure.builders.directors.build_prepare import _derived_few_shot_seed
from spectramr.infrastructure.builders.directors.data_pipeline_director import DataPipelineDirector
from tests.utils.minimal_settings import covered_keys, minimal_settings_for

pytestmark = pytest.mark.unit

POOL = [{"subject_id": f"s{i}", "primary_path": f"s{i}.h5"} for i in range(8)]


def _crate_few_shot(records, n, seed):
    """The crate draw on ``records`` alone: the oracle for the selected subjects."""
    from spectramr_io import split_records

    ids = [r["subject_id"].casefold() for r in records]
    empty = {"kind": "pre_split", "by": "indices", "val": [], "test": []}
    train, _, _, selected, _ = split_records({"subject_id": ids}, empty, 0, {"few_shot": (n, seed)})
    return [records[i] for i in train], list(selected)


def _with_few_shot(settings, seed):
    few_shot = FewShotConfigSchema(num_subjects=3, seed=seed)
    split = settings.data.split.model_copy(update={"few_shot": few_shot})
    return settings.data.model_copy(update={"split": split})


@pytest.fixture(scope="module")
def settings():
    return minimal_settings_for(covered_keys()[0])


def test_no_few_shot_derives_nothing(settings) -> None:
    assert settings.data.split.few_shot is None
    assert _derived_few_shot_seed(settings, settings.data) is None


def test_an_unset_seed_draws_with_the_split_seed_of_the_plan(settings) -> None:
    data = _with_few_shot(settings, None)
    derived = _derived_few_shot_seed(settings, data)
    assert derived == SeedPlan.from_settings(settings).split_seed("few_shot", data.dataset_type)
    sink = SiteSplitSink(derived_few_shot_seed=derived)
    train, _ = partition_pre_split(data.split, list(POOL), [], sink, seed=0)
    assert train == _crate_few_shot(list(POOL), 3, derived)[0]
    assert (sink.few_shot["seed"], sink.few_shot["seed_origin"]) == (derived, "derived")


def test_an_explicit_seed_is_used_as_given(settings) -> None:
    data = _with_few_shot(settings, 5)
    sink = SiteSplitSink(derived_few_shot_seed=_derived_few_shot_seed(settings, data))
    partition_pre_split(data.split, list(POOL), [], sink, seed=0)
    assert (sink.few_shot["seed"], sink.few_shot["seed_origin"]) == (5, "explicit")


def test_a_manifest_build_stamps_the_partition_seed_its_loader_drew_from(settings) -> None:
    kspace = settings.model_copy(
        update={"data": settings.data.model_copy(update={"dataset_type": "kspace"})}
    )
    pool = [{"subject_id": f"s{i}", "primary_path": f"s{i}.h5"} for i in range(6)]
    index = mock.MagicMock(train=pool[:4], val=pool[4:], test=[])
    with mock.patch.object(ManifestLoader, "load_index", return_value=index) as loader:
        build = build_prepare.prepare_build(
            DataPipelineDirector(kspace), 0, False, False, SplitRole.TRAINING, False, False
        )
    expected = SeedPlan.for_data(kspace).partition_seed("kspace")
    assert build.stamps["partition_seed"] == expected
    assert loader.call_args.args[1] == expected


class _StopBuildError(Exception):
    """Raised by the spy sink so ``prepare_build`` stops once the sink is constructed."""


def test_prepare_build_hands_the_derived_seed_to_the_sink(settings, monkeypatch) -> None:
    from dataclasses import dataclass
    from types import SimpleNamespace

    import spectramr.data.index.manifest_loader  # noqa: F401  (binds the real sink before the spy)
    from spectramr.data.splits import site_split_apply
    from spectramr.infrastructure.builders.directors import build_prepare

    @dataclass(frozen=True)
    class _Prov:
        loader_plan: object = None

    plan = SimpleNamespace(
        route="fastmri",
        stamp=dict,
        digest=lambda: "d",
        worker_decisions=dict,
    )
    monkeypatch.setattr(build_prepare, "loader_plan_for", lambda *a, **k: plan)
    seen = {}

    def _spy(**kwargs):
        seen.update(kwargs)
        raise _StopBuildError

    monkeypatch.setattr(site_split_apply, "SiteSplitSink", _spy)
    data = _with_few_shot(settings, None).model_copy(update={"dataset_type": "m4raw"})
    director = SimpleNamespace(
        _config=settings.model_copy(update={"data": data}), split_provenance=_Prov()
    )
    with pytest.raises(_StopBuildError):
        build_prepare.prepare_build(director, 0, False, False, "training", False, False)
    assert seen["derived_few_shot_seed"] == SeedPlan.from_settings(settings).few_shot_seed(
        data.dataset_type
    )
