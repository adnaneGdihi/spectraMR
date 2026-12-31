"""Planted partial-Fourier arms: the pattern, the axis and the length of the one-sided block."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.validation.witness.checks import classical_recon_checks as crc
from tests.unit.infrastructure.validation.witness.checks.test_classical_recon_checks import (
    META,
    _settings,
)

_PF = {
    **META,
    "name": "homodyne",
    "required": ["mask"],
    "sampling": "partial_fourier",
    "output_domain": "coil_images",
    "outputs": [("coil_images", "complex64", "as_input")],
    "quality": [],
}


def _arm(lines=195, axis: str | None = "w", **mask) -> SimpleNamespace:
    settings = _settings(output_transform="sense_weighted_magnitude")
    block = {"name": "partial_fourier", "fraction": 0.75, "side": "positive"}
    pattern = mask.pop("pattern", None) or block | mask
    kwargs = {"mode": "same", "acceleration": 1.0, "pattern": pattern}
    entry = SimpleNamespace(name="complementary_rep_masking", kwargs=kwargs)
    settings.data.processing.transforms = [entry]
    settings.data.acquisition = SimpleNamespace(acquired_pe_lines=lines)
    settings.data.sampling = SimpleNamespace(patch_size=[256, 256, 1])
    settings.model.out_channels = 8
    settings.model.model_kwargs = {"solver_params": {} if axis is None else {"pe_axis": axis}}
    return settings


@pytest.mark.parametrize("lines", [195, {"T1": 195, "FLAIR": 198}, None, "measured"])
@pytest.mark.parametrize("side", ["positive", "negative"])
def test_a_one_sided_block_has_no_defect(lines, side) -> None:
    assert crc.classical_recon_defects(_arm(lines, side=side), _PF) == []


@pytest.mark.parametrize("pattern", ["cartesian_1d", "equispaced", "poisson_disk"])
def test_planted_every_other_pattern_is_still_refused(pattern: str) -> None:
    [(key, message)] = crc.classical_recon_defects(_arm(pattern=pattern), _PF)
    assert key.endswith("[complementary_rep_masking].pattern") and "one-sided" in message


@pytest.mark.parametrize("sampling", ["incoherent", "lattice_with_calibration", "uniform"])
def test_planted_a_one_sided_block_under_a_method_built_for_another_mask(sampling: str) -> None:
    meta = {**_PF, "sampling": sampling}
    defects = crc.classical_recon_defects(_arm(), meta)
    assert any(k.endswith(".pattern") and "samples are one-sided" in m for k, m in defects)


@pytest.mark.parametrize("axis", ["h", None])
def test_planted_the_axis_the_loader_does_not_leave_out(axis: str | None) -> None:
    [(key, message)] = crc.classical_recon_defects(_arm(axis=axis), _PF)
    assert key.endswith("pe_axis") and "set pe_axis: w" in message


@pytest.mark.parametrize("lines", [195, {"T1": 195, "FLAIR": 230}])
def test_planted_a_block_shorter_than_half_the_plane(lines) -> None:
    [(key, message)] = crc.classical_recon_defects(_arm(lines, fraction=0.625), _PF)
    assert key.endswith("].pattern.fraction") and "is 122" in message
    assert crc.classical_recon_defects(_arm(256, fraction=0.625), _PF) == []


def test_planted_a_fraction_the_mask_refuses() -> None:
    defects = crc.classical_recon_defects(_arm(fraction=0.4), _PF)
    assert any("between 0.5 and 1.0" in message for _, message in defects)
