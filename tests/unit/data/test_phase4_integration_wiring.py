"""Integration tests pinning the Phase 4 transform / wrapper wiring.

These tests confirm that when a YAML enables a Phase 4 block, the
runtime actually composes the corresponding transform / wrapper into
the pipeline. Catches regressions where a schema is added but the
builder forgets to consume it (the original gap that prompted this audit).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.data import plane as tio
from spectramr.data.chain.chain_config_reader import chain_config_from_training_config
from spectramr.data.chain.chain_plan import build_transform_chain


def _proxy(data_cfg, accel=None):
    """Wrap a bare `data:` block the way every production call site does.

    The attribute is `undersampling`, not `acceleration`: the top-level block
    was renamed (RENAMES, fold posture) and `chain_config_reader` reads
    `config.undersampling`. A YAML still
    DECLARING `acceleration:` loads, which is why this proxy kept the old
    spelling without anyone noticing -- a fold rescues the document, never a
    Python attribute read.

    It also defaults to a real `AccelerationConfigSchema()` rather than None,
    since the reader walks into the block; None is what produced the
    "'NoneType' object is not iterable" pair.
    """
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema

    class _P:
        def __init__(self, d, a):
            self._d = d
            self.undersampling = a if a is not None else AccelerationConfigSchema()

        def __getattr__(self, n):
            return getattr(self._d, n)

    return _P(data_cfg, accel)


# ── Phase 4b: LoadAcquisitionMetadata in transform chain ─────────────────────


def test_acquisition_metadata_disabled_skips_loader() -> None:
    """Default YAML ⇒ no LoadAcquisitionMetadata in the chain."""
    cfg = DataConfigSchema()
    tcfg = chain_config_from_training_config(_proxy(cfg))
    train_tfm = build_transform_chain(tcfg, "train")
    names = [t.__class__.__name__ for t in train_tfm.transforms]
    assert "LoadAcquisitionMetadata" not in names


def test_acquisition_metadata_enabled_appends_loader() -> None:
    """YAML with acquisition_metadata.enabled=true ⇒ transform is added."""
    cfg = DataConfigSchema(
        acquisition_metadata={
            "enabled": True,
            "source": "yaml_inline",
            "fields": ["TE", "TR"],
            "defaults": {"TE": 4.5, "TR": 8.0},
        }
    )
    tcfg = chain_config_from_training_config(_proxy(cfg))
    train_tfm = build_transform_chain(tcfg, "train")
    names = [t.__class__.__name__ for t in train_tfm.transforms]
    assert "LoadAcquisitionMetadata" in names


def test_acquisition_metadata_in_val_transforms_too() -> None:
    """Metadata transform must fire on val too — inference parity."""
    cfg = DataConfigSchema(
        acquisition_metadata={
            "enabled": True,
            "source": "yaml_inline",
            "fields": ["TE"],
            "defaults": {"TE": 4.5},
        }
    )
    tcfg = chain_config_from_training_config(_proxy(cfg))
    val_tfm = build_transform_chain(tcfg, "val")
    names = [t.__class__.__name__ for t in val_tfm.transforms]
    assert "LoadAcquisitionMetadata" in names


# ── Phase 4b-extra: multi-echo bundling ──────────────────────────────────────


def test_multi_echo_disabled_skips_bundle() -> None:
    cfg = DataConfigSchema()
    tcfg = chain_config_from_training_config(_proxy(cfg))
    train_tfm = build_transform_chain(tcfg, "train")
    names = [t.__class__.__name__ for t in train_tfm.transforms]
    assert "BundleMultiEcho" not in names


def test_quantitative_enabled_appends_bundle_multi_echo() -> None:
    """quantitative.enabled=true ⇒ multi_echo bundler fires (validates TE list).

    The transform builder treats quantitative as the activation flag —
    when the user asks for parameter-map regression, multi-echo
    discipline is the only sensible default.
    """
    cfg = DataConfigSchema(
        quantitative={
            "enabled": True,
            "target_maps": ["t1", "t2"],
            "input_source": "contrasts",
        }
    )
    tcfg = chain_config_from_training_config(_proxy(cfg))
    train_tfm = build_transform_chain(tcfg, "train")
    names = [t.__class__.__name__ for t in train_tfm.transforms]
    assert "BundleMultiEcho" in names


# ── Phase 4b-extra: DWI metadata ─────────────────────────────────────────────


def test_dwi_metadata_disabled_skips_loader() -> None:
    cfg = DataConfigSchema()
    tcfg = chain_config_from_training_config(_proxy(cfg))
    train_tfm = build_transform_chain(tcfg, "train")
    names = [t.__class__.__name__ for t in train_tfm.transforms]
    assert "LoadDWIMetadata" not in names


def test_dwi_metadata_enabled_appends_loader() -> None:
    """When acquisition_metadata.fields includes b_value, LoadDWIMetadata fires."""
    cfg = DataConfigSchema(
        acquisition_metadata={
            "enabled": True,
            "source": "bids_json",
            "fields": ["TE", "b_value", "bvec"],
            "defaults": {},
        }
    )
    tcfg = chain_config_from_training_config(_proxy(cfg))
    train_tfm = build_transform_chain(tcfg, "train")
    names = [t.__class__.__name__ for t in train_tfm.transforms]
    assert "LoadDWIMetadata" in names


@pytest.mark.parametrize(("fields", "needed"), [(["b_value"], False), (["b_value", "bvec"], True)])
def test_a_declared_bvec_reaches_the_dwi_loader(fields: list[str], needed: bool) -> None:
    cfg = DataConfigSchema(acquisition_metadata={"enabled": True, "fields": fields, "strict": True})
    chain = build_transform_chain(chain_config_from_training_config(_proxy(cfg)), "val")
    [loader] = [t for t in chain.transforms if type(t).__name__ == "LoadDWIMetadata"]
    assert (loader.strict, loader.needs_vectors) == (True, needed)


# ── Phase 4f Amendment I: coordinate grid ────────────────────────────────────


def test_coord_emission_disabled_skips_transform() -> None:
    cfg = DataConfigSchema()
    tcfg = chain_config_from_training_config(_proxy(cfg))
    train_tfm = build_transform_chain(tcfg, "train")
    names = [t.__class__.__name__ for t in train_tfm.transforms]
    assert "CoordinateGridTransform" not in names


def test_coord_emission_enabled_appends_transform() -> None:
    cfg = DataConfigSchema(
        emit_coordinates={"enabled": True, "normalize": True}
    )
    tcfg = chain_config_from_training_config(_proxy(cfg))
    train_tfm = build_transform_chain(tcfg, "train")
    names = [t.__class__.__name__ for t in train_tfm.transforms]
    assert "CoordinateGridTransform" in names


def test_coord_emission_runs_after_spatial_ops() -> None:
    """CoordinateGridTransform must be the LAST entry (after final
    EnsureSpatialConsistency) so coord_resolution matches final shape."""
    cfg = DataConfigSchema(
        emit_coordinates={"enabled": True, "normalize": True}
    )
    tcfg = chain_config_from_training_config(_proxy(cfg))
    train_tfm = build_transform_chain(tcfg, "train")
    names = [t.__class__.__name__ for t in train_tfm.transforms]
    # The chain terminates in _SyncSubjectAttributes (#1213), a bookkeeping no-op
    # that re-binds ``Subject.__dict__`` and changes no shape, so
    # ``coord_resolution`` still matches the final shape at names[-2].
    assert names[-1] == "_SyncSubjectAttributes"
    assert names[-2] == "CoordinateGridTransform"


# ── Phase 4f Amendment H + J: director-level wrappers ────────────────────────


def test_director_wraps_in_lazy_encode_when_enabled(
    tmp_path, monkeypatch
) -> None:
    """latent_diffusion.enabled=true ⇒ datasets are wrapped in LazyEncodeWrapper."""
    from spectramr.data.builders.lazy_encode import LazyEncodeWrapper
    from spectramr.infrastructure.builders.directors.optional_wrappers import wrap_lazy_encode

    # Write a dummy checkpoint (a module, since LazyEncodeWrapper expects
    # torch.save(module, ...) shape by default).
    ckpt_path = tmp_path / "dummy_ckpt.pt"
    torch.save(torch.nn.Identity(), str(ckpt_path))
    data_cfg = DataConfigSchema(
        latent_diffusion={
            "enabled": True,
            "stage1_checkpoint": str(ckpt_path),
        }
    )

    # Toy inner datasets.
    class _ToyDs:
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            return tio.Subject(input=tio.ScalarImage(tensor=torch.zeros(1, 2, 2, 2)))

    workers = SimpleNamespace(train=SimpleNamespace(workers=0), val=SimpleNamespace(workers=0))
    train_ds, val_ds = wrap_lazy_encode(_ToyDs(3), _ToyDs(2), data_cfg, workers)
    assert isinstance(train_ds, LazyEncodeWrapper)
    assert isinstance(val_ds, LazyEncodeWrapper)


def test_director_default_is_noop() -> None:
    """No Phase 4f blocks enabled ⇒ datasets pass through unchanged."""
    from spectramr.infrastructure.builders.directors.optional_wrappers import wrap_lazy_encode

    data_cfg = DataConfigSchema()  # all blocks disabled
    sentinel_train = object()
    sentinel_val = object()
    out_train, out_val = wrap_lazy_encode(sentinel_train, sentinel_val, data_cfg, None)
    assert out_train is sentinel_train
    assert out_val is sentinel_val
