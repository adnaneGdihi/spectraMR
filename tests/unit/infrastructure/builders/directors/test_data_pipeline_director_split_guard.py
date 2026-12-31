"""Where the split guard attaches in ``DataPipelineDirector`` (SPEC-LIFECYCLE-001 I10).

``build_dataloaders`` runs ``split_guard.guard_loader_split`` after ``create_datasets`` and
before the optional wrappers, on every route, and stamps ``split_provenance.split_hashes``.
The multi-domain route compares the union of the domains' trains with the served val.
Every production caller passes its ``split_role`` (an AST census).
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from spectramr.config.schemas.enums import SplitRole
from spectramr.config.settings import TrainingSettings
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.index.manifest_v1 import write_v1
from spectramr.data.plane import director_build
from spectramr.data.splits.split_guard import SplitLeakError
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)

pytestmark = pytest.mark.unit

_SRC = Path(__file__).resolve().parents[5] / "src" / "spectramr"


class _NamedRecords(TensorDataset):
    """A loader-ready dataset that already exposes ``split_records()``, as every type will."""

    def __init__(self, records: list) -> None:
        super().__init__(torch.zeros(len(records), 1, 8, 8))
        self._records = records

    def split_records(self) -> list:
        return list(self._records)


_TRAIN = [
    {"subject_id": "s1", "relative_path": "s1/a.h5", "file_id": "s1a"},
    {"subject_id": "s2", "relative_path": "s2/a.h5", "file_id": "s2a"},
]
_VAL = [{"subject_id": "s3", "relative_path": "s3/a.h5", "file_id": "s3a"}]

#: route -> (dataset_type, whether it reads its own train and val manifests v1, or is self-indexed).
_ROUTES = {
    "fastmri": ("kspace", True),
    "nifti": ("nifti", True),
    "npy_slice": ("npy_slice", False),
}


def _manifest(tmp_path: Path, name: str, records: list) -> Path:
    """The crate's v1 manifest of ``records`` (empty files under ``tmp_path``)."""
    rows = []
    for r in records:
        (tmp_path / r["relative_path"]).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / r["relative_path"]).touch()
        rows.append({"path": r["relative_path"], "subject_id": r["subject_id"], "contrast": "T1"})
    return write_v1("manifest_from_files", tmp_path, "brain_fastmri", rows, tmp_path / name)


def _settings(tmp_path: Path, dataset_type: str, source: str = "") -> TrainingSettings:
    path = tmp_path / f"{dataset_type}.yaml"
    path.write_text(
        textwrap.dedent(f"""
        config_version: '1.0'
        model: {{model_type: standard_unet, in_channels: 1, out_channels: 1}}
        training: {{training_mode: reconstruction, epochs: 1}}
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        logging: {{sinks: {{dir: {tmp_path / "logs"}}}}}
        data: {{dataset_type: {dataset_type}, {source}sampling: {{patch_size: [32, 32, 1]}}, loader: {{batch_size: 2}}}}
        """)
    )
    return TrainingSettings.from_yaml(str(path))


def _build(
    tmp_path, monkeypatch, route: str, train: list, val: list, domain_train=None, **kwargs
) -> DataPipelineDirector:
    monkeypatch.chdir(tmp_path)
    dataset_type, reads_manifests = _ROUTES[route]
    train_ds, val_ds = _NamedRecords(train), _NamedRecords(val)
    patches = [
        patch.object(
            DatasetInstantiator,
            "create_datasets",
            staticmethod(lambda *_a, **_k: (train_ds, val_ds)),
        ),
        patch.object(
            director_build,
            "build_plane_train_loader",
            lambda _route, request, *, plan: DataLoader(request.dataset, batch_size=1),
        ),
    ]
    source = ""
    if reads_manifests:
        index = _manifest(tmp_path, "train.json", train)
        val_index = _manifest(tmp_path, "val.json", val)
        source = (
            f"source: {{root: {tmp_path}, index_path: {index}, validation_index_path: {val_index}}}, "
        )
    director = DataPipelineDirector(_settings(tmp_path, dataset_type, source))
    director._domain_train = domain_train
    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        director.build_dataloaders(num_workers=0, pin_memory=False, **kwargs)
    return director


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_split_hashes_are_stamped_on_every_route(tmp_path, monkeypatch, route: str) -> None:
    director = _build(tmp_path, monkeypatch, route, _TRAIN, _VAL)
    hashes = director.split_provenance.split_hashes
    assert hashes is not None
    assert hashes["train"]["n_records"] == 2 and hashes["val"]["n_records"] == 1


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_the_build_guard_is_spectramr_io_guard_splits(tmp_path, monkeypatch, route: str) -> None:
    """Rule 16: the director's build reaches the crate's guard, once, and stamps its answer."""
    import spectramr_io

    from spectramr.data.splits import split_guard

    calls: list[tuple[list[str], str]] = []

    class _Spy:
        def guard_splits(self, splits, dataset):
            calls.append((sorted(splits), dataset))
            return spectramr_io.guard_splits(splits, dataset)

    monkeypatch.setattr(split_guard, "_IO", _Spy())
    director = _build(tmp_path, monkeypatch, route, _TRAIN, _VAL)
    assert calls == [(["train", "val"], _ROUTES[route][0])]
    hashes = director.split_provenance.split_hashes
    assert hashes is not None
    assert hashes["train"]["identity_source"] == "subject_field"


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_the_training_role_refuses_a_leaking_split(tmp_path, monkeypatch, route: str) -> None:
    with pytest.raises(SplitLeakError):
        _build(tmp_path, monkeypatch, route, _TRAIN, _TRAIN, split_role=SplitRole.TRAINING)


def test_the_evaluation_role_hashes_only_the_served_side(tmp_path, monkeypatch) -> None:
    """Test, calibration and infer copies set index_path == validation_index_path on purpose."""
    director = _build(
        tmp_path, monkeypatch, "fastmri", _TRAIN, _TRAIN, split_role=SplitRole.EVALUATION
    )
    hashes = director.split_provenance.split_hashes
    assert hashes is not None
    assert list(hashes) == ["val"]


def test_the_default_role_is_training() -> None:
    param = inspect.signature(DataPipelineDirector.build_dataloaders).parameters["split_role"]
    assert param.default is SplitRole.TRAINING


# --- every production caller declares its role ---------------------------------------------

#: file (under src/spectramr) -> (number of build_dataloaders calls, the role literal each
#: passes). Only the test and inference copies are EVALUATION; every train/val build is strict.
_CALLERS: dict[str, tuple[int, str | None]] = {
    "infrastructure/builders/directors/test_split.py": (1, "EVALUATION"),  # build_test_loader
    "pipelines/infer_director.py": (1, "EVALUATION"),  # run_infer_through_director
    "pipelines/session_export.py": (1, "TRAINING"),  # export_sessions: the arm's own validation split
    "infrastructure/training/builders/data_builder.py": (2, "TRAINING"),
    "pipelines/make.py": (2, "TRAINING"),  # make_dataset, make_dataloader
    "shared/utils/data_utils.py": (1, "TRAINING"),  # get_sample_batch
    "infrastructure/checkpoint_ops/runner_io.py": (1, None),  # build_loaders: the role is the table's
    # the train and the per-site validation sub-director builds
    "infrastructure/builders/directors/multi_domain.py": (2, "TRAINING"),
    # both sides of data.mixed, and both item kinds of scanner_twin.item_mix
    "infrastructure/builders/directors/mixed.py": (4, "TRAINING"),
}
_OUT_OF_SCOPE: set[str] = set()


def _calls() -> dict[str, list[ast.Call]]:
    found: dict[str, list[ast.Call]] = {}
    for path in _SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if ".build_dataloaders(" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "build_dataloaders"
            ):
                found.setdefault(path.relative_to(_SRC).as_posix(), []).append(node)
    return found


def test_the_caller_census_is_complete() -> None:
    """A new caller fails here until it is listed with the role it must pass."""
    calls = _calls()
    assert {f: len(c) for f, c in calls.items() if f not in _OUT_OF_SCOPE} == {
        f: n for f, (n, _) in _CALLERS.items()
    }


@pytest.mark.parametrize("caller", sorted(_CALLERS))
def test_every_caller_passes_its_split_role(caller: str) -> None:
    _, role = _CALLERS[caller]
    for call in _calls()[caller]:
        keyword = next((k for k in call.keywords if k.arg == "split_role"), None)
        assert keyword is not None, f"{caller}:{call.lineno} passes no split_role"
        if role is not None:
            assert ast.unparse(keyword.value) == f"SplitRole.{role}", f"{caller}:{call.lineno}"


# --- routes the guard must not skip -------------------------------------------------------


def test_a_self_indexed_dataset_without_split_records_is_refused(tmp_path, monkeypatch) -> None:
    """(d) through the director: a bare dataset cannot dodge the guard by naming nothing."""

    monkeypatch.setattr(_NamedRecords, "split_records", None)
    with pytest.raises(TypeError, match=r"dataset_type='npy_slice'.*split_records"):
        _build(tmp_path, monkeypatch, "npy_slice", _TRAIN, _VAL)


def test_the_served_union_of_domain_trains_is_checked_against_the_parent_val(
    tmp_path, monkeypatch
) -> None:
    """(e) data_builder builds the parent val after the domains: a domain subject in it leaks."""
    leaking = [*_TRAIN, {"subject_id": "s3", "relative_path": "s3/b.h5", "file_id": "s3b"}]
    with pytest.raises(SplitLeakError, match="s3"):
        _build(tmp_path, monkeypatch, "fastmri", _TRAIN, _VAL, domain_train=leaking)
    director = _build(tmp_path, monkeypatch, "fastmri", _VAL, _VAL, domain_train=_TRAIN)
    hashes = director.split_provenance.split_hashes
    assert hashes is not None
    assert hashes["train"]["n_records"] == 2


def _multi_domain_config():
    from spectramr.config.schemas.data import (
        DataConfigSchema,
        DomainConfigSchema,
        MultiDomainConfigSchema,
    )

    md = MultiDomainConfigSchema(
        enabled=True,
        balancing="federated_blocks",
        domains=[
            DomainConfigSchema(name=n, index_path=f"/idx/{n}.json", validation_index_path=f"/v/{n}")
            for n in ("a", "b")
        ],
    )
    return DataConfigSchema(multi_domain=md)


#: index path -> the records a domain build serves there.
_DOMAIN_RECORDS = {
    "/idx/a.json": [{"subject_id": "a1", "file_id": "a1f"}],
    "/idx/b.json": [{"subject_id": "b1", "file_id": "b1f"}],
    "/v/a": [{"subject_id": "a2", "file_id": "a2f"}],
    "/v/b": [{"subject_id": "a1", "file_id": "a1g"}],  # domain a's training subject, validated at site b
}


def _fake_domain_build(self, **kwargs):
    assert kwargs["split_role"] is SplitRole.TRAINING
    src = self._config.source
    self.served_records = {
        "train": _DOMAIN_RECORDS[src.index_path],
        "val": _DOMAIN_RECORDS[src.validation_index_path],
    }
    self.split_provenance = replace(self.split_provenance, split_hashes={"stamped": src.index_path})
    return object(), object()


def test_a_subject_trained_at_one_site_and_validated_at_another_is_refused(monkeypatch) -> None:
    """(e) per-site validation: each pair is disjoint, the union across sites is not."""
    monkeypatch.setattr(DataPipelineDirector, "build_dataloaders", _fake_domain_build)
    with pytest.raises(SplitLeakError, match="a1"):
        DataPipelineDirector(_multi_domain_config()).build_multi_domain_val_loader()


def test_the_domain_build_keeps_each_domain_stamp_and_the_train_union(monkeypatch) -> None:
    from spectramr.data.builders import multi_domain_loaders

    monkeypatch.setattr(DataPipelineDirector, "build_dataloaders", _fake_domain_build)
    monkeypatch.setattr(multi_domain_loaders, "build_balancer", lambda **_k: "balancer")
    director = DataPipelineDirector(_multi_domain_config())
    assert director.build_multi_domain_dataloaders() == "balancer"
    assert director.split_provenance.domains == {
        "a": {"stamped": "/idx/a.json"},
        "b": {"stamped": "/idx/b.json"},
    }
    assert director._domain_train == [{"subject_id": "a1", "file_id": "a1f"}, {"subject_id": "b1", "file_id": "b1f"}]
