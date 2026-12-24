"""Family 1 (no voxel touched) against the owners: the stamp and its guard, the bookkeeping
members, EnsureSpatialConsistency, and the two Python steps."""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane._parity_bindings import parity_only
from tests.unit.data.plane.project._parity import assert_same, build, kspace_entries, owner_tio
from tests.unit.data.plane.project._parity import plane as T

ext = twin(__name__, "spectramr.data.transforms.acquired_extent")
book = twin(__name__, "spectramr.data.transforms.chain_bookkeeping")
geo = twin(__name__, "spectramr.data.transforms.geometric")

PAIRS = [
    (ext.StampAcquiredExtent, P.StampAcquiredExtent, {}),
    (book._NoOpTransform, P._NoOpTransform, {}),
    (book._SyncSubjectAttributes, P._SyncSubjectAttributes, {}),
    (book._KSpaceToInputTransform, P._KSpaceToInputTransform, {}),
    (book._ValDebugStats, P._ValDebugStats, {}),
    (geo.EnsureSpatialConsistency, P.EnsureSpatialConsistency, {}),
    (geo.EnsureSpatialConsistency, P.EnsureSpatialConsistency, {"reference_affine": np.diag([2.0, 1, 1, 1])}),
]  # fmt: skip


def _without(entries, *keys):
    return {k: v for k, v in entries.items() if k not in keys}


@pytest.mark.parametrize(("owner", "port", "kw"), PAIRS)
@pytest.mark.parametrize("drop", [(), ("input", "target"), ("kspace",)])
def test_writes_what_the_owner_writes(owner, port, kw, drop):
    entries = _without(kspace_entries(), *drop)
    want = owner(**kw)(build(owner_tio, entries))
    source = build(T, entries)
    got = port(**kw)(source)
    assert_same(want, got)
    assert_same(build(owner_tio, entries), source, history=False)  # the input is untouched
    for key in got:
        assert getattr(got, key) is got[key]  # attributes in sync


@pytest.mark.parametrize("port", [P._KSpaceToInputTransform, P.EnsureSpatialConsistency])
def test_new_images_alias_without_a_copy_and_never_the_callers_buffers(port):
    """As the owner, a new image shares its source's tensor; a copying call still gives the
    output no buffer of the caller's subject (the copy-on-write copy is materialised)."""
    entries = _without(kspace_entries(), "input", "target")
    if port is P._KSpaceToInputTransform:
        out = port(copy=False)(build(T, entries))
        assert out["input"].data.data_ptr() == out["kspace"].data.data_ptr()
    for call in (port(), lambda s: T.Compose([port()])(s)):
        source = build(T, entries)
        with T.draw_scope("x", seed=1):
            out = call(source)
        theirs = {source[k].data.data_ptr() for k in source.get_images_names()}
        assert not theirs & {out[k].data.data_ptr() for k in out.get_images_names()}


@pytest.mark.parametrize("affine", [np.eye(3), np.eye(4)[:3], np.ones(16), torch.eye(5)])
def test_a_reference_affine_that_is_not_4x4_is_refused(affine):
    port = P.EnsureSpatialConsistency(reference_affine=affine)
    with pytest.raises(ValueError, match=r"^EnsureSpatialConsistency reference_affine must be 4x4$"):
        port(build(T, kspace_entries()))


def test_the_guard_passes_a_stamped_slice_and_refuses_a_moved_or_missing_stamp():
    entries = kspace_entries()
    for tio, cls in ((owner_tio, ext), (T, P)):
        s = cls.StampAcquiredExtent()(build(tio, entries))
        cls.RefuseSpatialAugmentationOfPaddedSlice()(s)
    errors = []
    for tio, cls in ((owner_tio, ext), (T, P)):
        moved = build(tio, {**entries, "acquired_extent": torch.tensor([1, 0, 0, 4, 8, 6])})
        bare = build(tio, entries)
        for s in (moved, bare):
            with pytest.raises(ValueError) as e:
                cls.RefuseSpatialAugmentationOfPaddedSlice()(s)
            errors.append(str(e.value))
    assert errors[:2] == errors[2:]


def _rust_chain():
    return T.Compose([
        P.StampAcquiredExtent(), P._NoOpTransform(), P._ValDebugStats(), P._SyncSubjectAttributes(),
    ])  # fmt: skip


@parity_only("plane_python_steps", owner="crates/spectramr_io/src/py/classes/chain_api.rs")
def test_the_python_steps_of_a_rust_chain_are_named():
    from spectramr.data.plane._native import native

    assert native.plane_python_steps(_rust_chain()) == ["_ValDebugStats"]


# Keeps its recorded name: the frozen twin's tape is keyed by it.
def test_stages_run_inside_a_rust_chain_and_python_steps_are_named():
    chain = _rust_chain()
    with T.draw_scope("x", seed=1):
        got = chain(build(T, kspace_entries()))
    want = owner_tio.Compose([
        ext.StampAcquiredExtent(), book._NoOpTransform(), book._ValDebugStats(),
        book._SyncSubjectAttributes(),
    ])(build(owner_tio, kspace_entries()))  # fmt: skip
    assert_same(want, got, history=False)
    assert [n for n, _ in got.applied_transforms][-4:] == [n for n, _ in want.applied_transforms][
        -4:
    ]


def test_val_debug_stats_logs_as_the_owner(caplog):
    with caplog.at_level(logging.DEBUG, logger=P._ValDebugStats.__module__):
        P._ValDebugStats()(build(T, kspace_entries()))
    assert any("[VAL-DEBUG] input (magnitude)" in r.message for r in caplog.records)


def test_the_sidecar_loaders_are_python_steps_with_the_owners_signature():
    import inspect

    acquisition_metadata = twin(__name__, "spectramr.data.transforms.acquisition_metadata")
    dwi_metadata = twin(__name__, "spectramr.data.transforms.dwi_metadata")

    for owner, port in (
        (acquisition_metadata.LoadAcquisitionMetadata, P.LoadAcquisitionMetadata),
        (dwi_metadata.LoadDWIMetadata, P.LoadDWIMetadata),
    ):
        signature = inspect.signature(port.__init__)
        # ``needs_vectors`` came after the owner: its records carried no b-values.
        kept = [p for name, p in signature.parameters.items() if name != "needs_vectors"]
        assert twin_run(lambda c: str(inspect.signature(c.__init__)), owner) == str(
            signature.replace(parameters=kept)
        )
        assert "_plane_stage" not in port.__dict__
    with pytest.raises(ValueError, match="no source file recorded"):
        P.LoadDWIMetadata(strict=True)(build(T, kspace_entries()))
