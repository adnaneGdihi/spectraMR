"""``OperatorConsistentAugmentation`` as a Rust stage
(``transforms::project::operator_consistent``). Both validate the options and build the
noise sampler through ``stage_common.stage_options``; the stage receives the sampler's Cholesky
factor and noise scale. The grid element and the noise are drawn per sample from Philox streams
keyed as the owner's generators, so they match in distribution only; given the owner's draws the
k-space agrees within the FFT tolerance and the maps bitwise. Only the transform is ported: the
chain-head mounting (``mount_at_chain_head``) stays the builder's, and the owner's ``draw_element``
and ``resimulate`` helpers are not on this class."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.coil_keys import NON_COIL_KEYS
from spectramr.data.stage_common import stage_records
from spectramr.data.stage_common.stage_keys import AUGMENTATION_RANDOMNESS
from spectramr.data.stage_common.stage_options import GridGroup, operator_consistent_options
from spectramr.infrastructure.physics.m4raw_noise_sampler import M4RawNoiseSampler

_OPTIONS = (
    "groups",
    "kspace_keys",
    "source_key",
    "pe_axis",
    "noise_sampler",
    "sigma",
    "max_shift",
    "run_seed",
)


@register_transform(
    "operator_consistent_augmentation",
    randomness=AUGMENTATION_RANDOMNESS,
    placement="head_augmentation",
    produces=("operator_consistent_augmentation_record",),
    requires=("sensitivity_complex",),
    modifies=("sensitivity_complex", "sensitivity", "kspace"),
)
class OperatorConsistentAugmentation(NativeStage, Transform):
    _plane_stage = "OperatorConsistentAugmentation"
    _non_coil_keys = NON_COIL_KEYS
    RANDOMNESS = AUGMENTATION_RANDOMNESS

    def __init__(
        self,
        groups: Sequence[GridGroup | str],
        noise_sampler: M4RawNoiseSampler | None = None,
        sigma: float | None = None,
        *,
        pe_axis: str,
        kspace_keys: Sequence[str] = ("kspace",),
        source_key: str | None = None,
        max_shift: int = 4,
        run_seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        declared = operator_consistent_options(
            groups,
            noise_sampler,
            sigma,
            pe_axis=pe_axis,
            kspace_keys=kspace_keys,
            source_key=source_key,
            max_shift=max_shift,
            run_seed=run_seed,
        )
        # A subclass may draw its own way; the stage reproduces only M4RawNoiseSampler.sample.
        if type(declared["noise_sampler"]) is not M4RawNoiseSampler:
            raise TypeError(
                "OperatorConsistentAugmentation on the plane draws M4RawNoiseSampler noise; "
                f"got {type(declared['noise_sampler']).__name__}"
            )
        for name in _OPTIONS:
            setattr(self, name, declared[name])
        self._noise_scale = declared["_noise_scale"]
        self._noise_chol = declared["noise_sampler"]._chol

    def _plane_options(self) -> dict[str, object]:
        chol = torch.view_as_real(self._noise_chol.to(torch.complex128).resolve_conj())
        return {
            "groups": [g.value for g in self.groups],
            "sigma": float(self.sigma),
            "max_shift": self.max_shift,
            "pe_axis": self.pe_axis,
            "kspace_keys": list(self.kspace_keys),
            "source_key": self.source_key,
            "run_seed": self.run_seed,
            "chol": chol.contiguous().numpy(),
            "noise_scale": float(self._noise_scale),
            "non_coil": list(self._non_coil_keys),
        }

    applied_record = stage_records.operator_consistent_record
