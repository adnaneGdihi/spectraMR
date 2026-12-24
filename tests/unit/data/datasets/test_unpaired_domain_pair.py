"""Unit tests for UnpairedDomainDataset (independent domain-A / domain-B draws).

IO is mocked: every file loads as a constant tensor whose value identifies the
file, so each sample's provenance can be read back from its tensor.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from spectramr.config.schemas.data import DataPairingConfigSchema
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.index.contrast_records import ContrastConfig
from spectramr.data.plane.datasets import ContrastAwarePairedDataset as PlanePaired
from spectramr.data.plane.datasets import UnpairedDomainDataset as PlaneUnpaired
from spectramr.data.plane.datasets.contrast_aware import ContrastAwarePairedDataset
from spectramr.data.plane.datasets.unpaired import UnpairedDomainDataset
from tests.utils.data_config_stub import DataConfigStub

_IO_FACTORY_PATCH = "spectramr.data.io_strategies.IOStrategyFactory.get"

# Subject i owns ULF file /a/ulf{i} (domain A) and HF file /b/hf{i} (domain B).
# Subject 5 is unpaired: ULF only.
_RECORDS = [
    {
        "subject_id": f"sub-000{i}",
        "primary_path": f"/a/ulf{i}.nii.gz",
        "target_path": f"/b/hf{i}.nii.gz" if i <= 4 else None,
        "file_id": f"sub-000{i}_T1w",
    }
    for i in range(1, 6)
]
_VALUE = {f"/a/ulf{i}.nii.gz": float(i) for i in range(1, 6)}
_VALUE.update({f"/b/hf{i}.nii.gz": float(i) for i in range(1, 5)})


def _fake_load(path: str) -> torch.Tensor:
    return torch.full((1, 4, 4, 2), _VALUE[str(path)])


def _io():
    io = MagicMock()
    io.load.side_effect = _fake_load
    return io


def _contrast(name: str) -> ContrastConfig:
    return ContrastConfig(name=name, normalization="none")


@pytest.fixture
def ds_factory():
    def make(index=_RECORDS, **kw):
        with patch(_IO_FACTORY_PATCH, return_value=_io()):
            return UnpairedDomainDataset(
                index=index,
                input_contrast=_contrast("ULF_64mT"),
                target_contrast=_contrast("HF_3T"),
                **kw,
            )

    return make


class TestIndependentDraws:
    def test_held_out_subject_in_train_index_raises(self, ds_factory):
        with pytest.raises(ValueError, match="held-out subjects"):
            ds_factory(exclude_subjects={"sub-0002"})

    def test_missing_domain_raises(self, ds_factory):
        unpaired_only = [dict(r, target_path=None) for r in _RECORDS]
        with pytest.raises(ValueError, match="needs both domains"):
            ds_factory(index=unpaired_only)

class TestInstantiatorBranch:
    @staticmethod
    def _cfg(unpaired: bool, disjoint: bool = False):
        cfg = DataConfigStub()
        cfg.pairing = DataPairingConfigSchema(
            unpaired_training=unpaired, disjoint_subjects=disjoint
        )
        cfg.input_contrast = SimpleNamespace(
            model_dump=lambda: {"name": "ULF_64mT", "normalization": "none"}
        )
        cfg.target_contrast = SimpleNamespace(
            model_dump=lambda: {"name": "HF_3T", "normalization": "none"}
        )
        return cfg

    def test_unpaired_training_builds_domain_dataset_with_paired_val(self):
        train_index = [r for r in _RECORDS if r["subject_id"] != "sub-0001"]
        val_index = [_RECORDS[0]]  # sub-0001 is the held-out subject
        with patch(_IO_FACTORY_PATCH, return_value=_io()):
            train_ds, val_ds = DatasetInstantiator._create_contrast_aware(
                self._cfg(unpaired=True, disjoint=True), train_index, val_index, None, None
            )
            assert isinstance(train_ds, PlaneUnpaired)
            assert isinstance(val_ds, PlanePaired)
            assert all(r["subject_id"] != "sub-0001" for r in train_ds.a_pool + train_ds.b_pool)

    def test_paired_default_keeps_paired_dataset(self):
        train_index = [r for r in _RECORDS if r["subject_id"] != "sub-0001"]
        with patch(_IO_FACTORY_PATCH, return_value=_io()):
            train_ds, _ = DatasetInstantiator._create_contrast_aware(
                self._cfg(unpaired=False), train_index, [_RECORDS[0]], None, None
            )
        assert isinstance(train_ds, PlanePaired)

    def test_leak_into_training_raises_through_instantiator(self):
        with (
            patch(_IO_FACTORY_PATCH, return_value=_io()),
            pytest.raises(ValueError, match="held-out subjects"),
        ):
            DatasetInstantiator._create_contrast_aware(
                self._cfg(unpaired=True), _RECORDS, [_RECORDS[1]], None, None
            )


class TestOneSidedBuildRefusesTheOtherSide:
    """A one-sided build refuses the unbuilt split's configuration as a two-sided one does."""

    @staticmethod
    def _cfg(**pairing):
        cfg = TestInstantiatorBranch._cfg(unpaired=True)
        cfg.pairing = DataPairingConfigSchema(unpaired_training=True, **pairing)
        return cfg

    @staticmethod
    def _errors(cfg, train, val, sides):
        from spectramr.data.builders.dataset_routes import BuildSides

        out = []
        for s in (BuildSides.BOTH, sides):
            with patch(_IO_FACTORY_PATCH, return_value=_io()), pytest.raises(Exception) as info:
                DatasetInstantiator._create_contrast_aware(cfg, train, val, None, None, sides=s)
            out.append((type(info.value), str(info.value)))
        return out

    def test_val_only_refuses_a_training_split_with_one_domain(self):
        from spectramr.data.builders.dataset_routes import BuildSides

        train = [dict(r, target_path=None) for r in _RECORDS[1:]]
        both, val_only = self._errors(self._cfg(), train, [_RECORDS[0]], BuildSides.VAL)
        assert both == val_only and "needs both domains" in both[1]

    def test_train_only_refuses_a_validation_mode_the_paired_dataset_cannot_serve(self):
        from spectramr.data.builders.dataset_routes import BuildSides

        cfg = self._cfg(bidirectional_mode="hf_to_hf")
        both, train_only = self._errors(cfg, _RECORDS[1:4], [_RECORDS[0]], BuildSides.TRAIN)
        assert both == train_only and both[0] is NotImplementedError


class TestRefuseUnbuilt:
    def test_unpaired_runs_the_pool_checks(self):
        with pytest.raises(ValueError, match="held-out subjects"):
            UnpairedDomainDataset.refuse_unbuilt(
                index=_RECORDS,
                input_contrast=_contrast("ULF_64mT"),
                target_contrast=_contrast("HF_3T"),
                exclude_subjects={"sub-0001"},
            )

    def test_paired_runs_the_mode_check_and_builds_nothing(self):
        kw = {"index": _RECORDS, "input_contrast": _contrast("A"), "target_contrast": _contrast("B")}
        with patch(_IO_FACTORY_PATCH) as io_get:
            with pytest.raises(NotImplementedError, match="hf_to_hf"):
                ContrastAwarePairedDataset.refuse_unbuilt(bidirectional_mode="hf_to_hf", **kw)
            assert ContrastAwarePairedDataset.refuse_unbuilt(**kw) is None
        io_get.assert_not_called()
