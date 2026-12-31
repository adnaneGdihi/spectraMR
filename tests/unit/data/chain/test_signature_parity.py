"""The val-chain signature a PLANE chain hashes to equals the one the torchio owner chain gave.

A checkpoint stores the signature of the chain it trained under (torchio-era runs stored the
owner's); ``enforce_train_infer_parity`` rejects an inference load whose signature differs, so the
signature must not move when the chain is built from the plane classes. ``_OWNER`` was computed
with ``classes=OWNER`` while torchio was installed.
"""

from __future__ import annotations

import pytest

from spectramr.config.schemas.data import (
    DataConfigSchema,
    ResampleConfigSchema,
)
from spectramr.config.schemas.physics import PhysicsConfigSchema
from spectramr.data.chain.signature import compute_infer_signature


class _Settings:
    def __init__(self, data=None, physics=None):
        self.data = data or DataConfigSchema()
        self.undersampling = None
        if physics is not None:
            self.physics = physics


def _patch(size):
    return _Settings(DataConfigSchema(sampling={"patch_size": size}))


def _twin():
    acq = {"phase_encode_axis": -1, "acquired_pe_lines": 32}
    physics = PhysicsConfigSchema(digital_twin={"apply_as_transform": True})
    return _Settings(DataConfigSchema(acquisition=acq), physics)


def _resample():
    rc = ResampleConfigSchema(enabled=True, strategy="isotropic", target_spacing=(1.0, 1.0, 1.0))
    return _Settings(DataConfigSchema(resample=rc))


FIXTURES = {
    "default": _Settings,
    "patch_16_16_1": lambda: _patch((16, 16, 1)),
    "patch_auto": lambda: _patch("auto"),
    "digital_twin": _twin,
    "resample_isotropic": _resample,
}

_OWNER = {
    "default": "4f13082b0dd70aec82b54ca050c0af242595b5f28dcaccd455af57bd9326df14",
    "patch_16_16_1": "05bcde3755ccf163b4ab865104bb636d86d89fa643daa737090dce26bc25b495",
    "patch_auto": "1db13c86548974e326e278737b49dc2970a02accffddf89b8aca52aeabb5b75a",
    "digital_twin": "a07ffa93665b23c8d95c2f96c02481ef3362a402a05d22e4361ad70a2c31ce20",
}
#: Of the owner, whose resample ran after the positions were dropped and so left the input alone.
_ISOTROPIC_WITHOUT_EFFECT = "7fce6daba627aa7ffa3741666b4ef2e537594120c4cbb30bdc293a2e8fd47b38"


@pytest.mark.parametrize("name", _OWNER)
def test_plane_signature_equals_the_recorded_owner_signature(name):
    assert compute_infer_signature(FIXTURES[name]()) == _OWNER[name]


def test_a_checkpoint_from_an_isotropic_resample_without_effect_is_not_taken_for_a_new_one():
    assert compute_infer_signature(_resample()) != _ISOTROPIC_WITHOUT_EFFECT


def test_the_signature_walk_asks_the_plane(monkeypatch):
    from spectramr.data.plane_spec import chain_classes as cc

    asked: list[str] = []

    def spy(cls, name):
        real = getattr(cls, name)
        real_fn = real.fget if isinstance(real, property) else real

        def call(self, *args, **kwargs):
            asked.append(f"{cls.__name__}.{name}")
            return real_fn(self, *args, **kwargs)

        monkeypatch.setattr(cls, name, property(call) if isinstance(real, property) else call)

    for name in ("stock", "twin", "dataset"):
        spy(type(cc.PLANE), name)
    compute_infer_signature(_Settings())
    assert "_Plane.stock" in asked and "_Plane.twin" in asked
