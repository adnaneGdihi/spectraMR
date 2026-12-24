"""``coil_whitening``: every coil key mixed by ``Sigma^{-1/2}`` at the chain head.

Slices are ``C=4`` coils at ``H=6`` by ``W=10`` with three slices, so a mix on the wrong
axis changes the shape or the values instead of passing.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.config.schemas.data import CoilsConfigSchema, CoilWhiteningConfigSchema
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_config_reader import chain_config_from_training_config
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.chain.registry import build_transform, get_transform
from spectramr.data.plane.project.coil_whitening import CoilWhitening
from spectramr.data.plane.project.normalization import KSpaceNormalizationTransform
from spectramr.data.stage_common.stage_keys import UNWHITENER_KEY
from spectramr.infrastructure.physics.coil_basis import (
    measurement_noise_sigma,
    unit_coil_rss,
    zca_whitener,
)
from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance

_C, _H, _W, _S = 4, 6, 10, 3
_SRC = Path(__file__).resolve().parents[4] / "src"


def _interleaved(z: torch.Tensor) -> torch.Tensor:
    """``(C, H, W, S)`` complex -> ``(2C, H, W, S)`` real ``[Re0, Im0, Re1, ...]``."""
    return torch.view_as_real(z).permute(0, 4, 1, 2, 3).reshape(2 * z.shape[0], *z.shape[1:])


def _complex(real: torch.Tensor) -> torch.Tensor:
    return torch.complex(real[0::2], real[1::2])


def _coils(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.complex(
        torch.randn(_C, _H, _W, _S, generator=gen), torch.randn(_C, _H, _W, _S, generator=gen)
    )


def _scan_cov(seed: int = 7) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    a = torch.complex(torch.randn(_C, _C, generator=gen), torch.randn(_C, _C, generator=gen))
    return (a @ a.conj().T / _C + torch.eye(_C)).to(torch.complex64)


def _mix(w: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """The reference: ``W`` applied on the coil axis 0 of ``(C, H, W, S)``."""
    return torch.einsum("ij,jhws->ihws", w.to(z.dtype), z)


def _full_subject(cov: torch.Tensor | None = None) -> tio.Subject:
    maps = _coils(9)
    subject = tio.Subject(
        input=tio.ScalarImage(tensor=_interleaved(_coils(0))),
        target=tio.ScalarImage(tensor=_interleaved(_coils(1))),
        kspace=tio.ScalarImage(tensor=_interleaved(_coils(1))),
        measured_kspace=tio.ScalarImage(tensor=_interleaved(_coils(2))),
        input_alt=tio.ScalarImage(tensor=_interleaved(_coils(3))),
        heldout_a=tio.ScalarImage(tensor=_interleaved(_coils(4))),
        sensitivity_complex=tio.ScalarImage(tensor=maps),
        sensitivity=tio.ScalarImage(tensor=maps.abs()),
        mask=tio.LabelMap(tensor=torch.ones(1, _H, _W, _S)),
    )
    if cov is not None:
        subject["noise_covariance"] = cov
    return subject


_COIL_KEYS = ("input", "target", "kspace", "measured_kspace", "input_alt", "heldout_a")


# -- every coil key, the maps, the covariance ----------------------------------------------




def test_a_magnitude_beside_complex_maps_stays_the_exact_modulus() -> None:
    """M4Raw, preprocessed and ESPIRiT serve ``sensitivity`` as a modulus: unchanged behaviour."""
    out = CoilWhitening(source="scan")(_full_subject(_scan_cov()))
    assert not torch.is_complex(out["sensitivity"].data)
    assert torch.equal(out["sensitivity"].data, out["sensitivity_complex"].data.abs())


def test_complex_maps_under_sensitivity_are_whitened_once_and_stay_complex() -> None:
    """The fastMRI builder serves one complex tensor under both map keys."""
    cov = _scan_cov()
    raw = _full_subject(cov)
    maps = raw["sensitivity_complex"].data
    raw["sensitivity"] = tio.ScalarImage(tensor=maps)
    expected = unit_coil_rss(_mix(zca_whitener(cov)[0], maps.clone()), coil_dim=0)
    out = CoilWhitening(source="scan")(raw)
    sens = out["sensitivity"].data
    assert torch.is_complex(sens)
    assert torch.equal(sens, out["sensitivity_complex"].data)
    torch.testing.assert_close(sens, expected, rtol=1e-5, atol=1e-5)


def test_a_complex_coil_image_keeps_its_layout() -> None:
    z = _coils(0)
    out = CoilWhitening(source="scan")(
        tio.Subject(input=tio.ScalarImage(tensor=z), noise_covariance=_scan_cov())
    )
    torch.testing.assert_close(out["input"].data, _mix(zca_whitener(_scan_cov())[0], z))


def test_the_committed_source_whitens_with_the_m4raw_matrix() -> None:
    raw = _full_subject()
    expected = _complex(raw["input"].data)
    out = CoilWhitening(source="committed", dataset_type="m4raw")(raw)
    w, _ = zca_whitener(single_repetition_covariance(dtype=torch.complex128))
    torch.testing.assert_close(_complex(out["input"].data), _mix(w, expected), rtol=1e-5, atol=1e-5)




# -- what it refuses -----------------------------------------------------------------------


def test_a_magnitude_only_map_key_raises() -> None:
    subject = _full_subject(_scan_cov())
    subject.remove_image("sensitivity_complex")
    with pytest.raises(ValueError, match="magnitude map cannot be whitened"):
        CoilWhitening(source="scan")(subject)


def test_an_unknown_key_with_foreign_channels_raises() -> None:
    subject = _full_subject(_scan_cov())
    subject.add_image(tio.ScalarImage(tensor=torch.randn(3, _H, _W, _S)), "scout")
    with pytest.raises(ValueError, match="cannot whiten 'scout'"):
        CoilWhitening(source="scan")(subject)


def test_a_coil_count_the_covariance_does_not_describe_raises() -> None:
    subject = tio.Subject(input=tio.ScalarImage(tensor=torch.randn(6, _H, _W, _S)))
    with pytest.raises(ValueError, match="is not 4 coils"):
        CoilWhitening(source="committed", dataset_type="m4raw")(subject)


@pytest.mark.parametrize("dataset_type", ["kspace", "fastmri_kspace", None])
def test_the_committed_source_off_m4raw_raises(dataset_type) -> None:
    with pytest.raises(ValueError, match="whitens with the M4Raw noise covariance"):
        CoilWhitening(source="committed", dataset_type=dataset_type)


def test_the_scan_source_without_a_published_covariance_raises() -> None:
    with pytest.raises(ValueError, match="needs the scan's noise_covariance"):
        CoilWhitening(source="scan")(_full_subject())


def test_an_unknown_source_raises() -> None:
    with pytest.raises(ValueError, match="source must be one of"):
        CoilWhitening(source="espirit")


# -- noise: identity covariance, and the level the guard reads -----------------------------


def test_whitened_noise_has_identity_covariance_and_the_whitened_level() -> None:
    """Raw committed-covariance noise through whitening and the normalisation: the
    per-coil covariance is I / scale^2, and the guard's sigma is 1 / scale."""
    cov = single_repetition_covariance(dtype=torch.complex128)
    gen = torch.Generator().manual_seed(0)
    n = 64 * 64 * 4
    white = (
        torch.complex(
            torch.randn(_C, n, generator=gen, dtype=torch.float64),
            torch.randn(_C, n, generator=gen, dtype=torch.float64),
        )
        / 2**0.5
    )
    noise = (torch.linalg.cholesky(cov) @ white).to(torch.complex64).reshape(_C, 64, 64, 4)
    subject = tio.Subject(input=tio.ScalarImage(tensor=_interleaved(noise)))
    chain = tio.Compose(
        [
            CoilWhitening(source="committed", dataset_type="m4raw"),
            KSpaceNormalizationTransform(percentile=0.99),
        ]
    )
    out = chain(subject)
    scale = torch.as_tensor(out["kspace_scale"]).reshape(-1)
    z = _complex(out["input"].data).reshape(_C, -1).to(torch.complex128)
    empirical = (z @ z.conj().T) / z.shape[1] * float(scale[0]) ** 2
    torch.testing.assert_close(empirical, torch.eye(_C, dtype=empirical.dtype), atol=0.03, rtol=0)
    sigma = measurement_noise_sigma("whitened", scale, _C, "m4raw")
    assert float(sigma[0]) == pytest.approx(float(z.abs().pow(2).mean().sqrt()), rel=0.02)


# -- the production chain ------------------------------------------------------------------


def _config(**kwargs) -> TransformChainConfig:
    return TransformChainConfig(
        patch_size=(_H, _W, 1), acceleration=1, dataset_type="m4raw", **kwargs
    )


@pytest.mark.parametrize("role", ["train", "val"])
def test_it_runs_first_and_before_the_normalisation_in_both_chains(role) -> None:
    config = _config(coil_whitening_enabled=True, normalize_kspace=True)
    types = [type(t) for t in build_transform_chain(config, role).transforms]
    assert types.count(CoilWhitening) == 1
    assert types.index(CoilWhitening) < types.index(KSpaceNormalizationTransform)


@pytest.mark.parametrize("role", ["train", "val"])
def test_an_arm_without_whitening_gets_the_chain_it_had(role) -> None:
    """Enabling whitening inserts exactly one step; off, the chain holds none."""
    off = [type(t) for t in build_transform_chain(_config(), role).transforms]
    on = [
        type(t)
        for t in build_transform_chain(_config(coil_whitening_enabled=True), role).transforms
    ]
    assert CoilWhitening not in off
    on.remove(CoilWhitening)
    assert on == off


def test_a_declared_processing_transform_entry_raises() -> None:
    config = _config(extra_transforms=[("coil_whitening", {"source": "committed"})])
    with pytest.raises(ValueError, match=r"mounted by data\.coils\.whitening"):
        build_transform_chain(config, "val")


def test_the_knob_reaches_the_chain_from_the_schema() -> None:
    from tests.utils.data_config_stub import DataConfigStub

    cfg = DataConfigStub(
        dataset_type="m4raw",
        coils=CoilsConfigSchema(whitening=CoilWhiteningConfigSchema(enabled=True)),
    )
    built = chain_config_from_training_config(cfg)
    assert built.coil_whitening_enabled and built.coil_whitening_source == "committed"


def test_it_is_registered_without_randomness() -> None:
    entry = get_transform("coil_whitening")
    from spectramr.data.plane import project as plane_project

    assert entry.cls is plane_project.CoilWhitening and entry.randomness == "none"
    assert UNWHITENER_KEY in entry.produces
    assert isinstance(build_transform("coil_whitening", source="scan"), CoilWhitening)


def test_a_cold_interpreter_resolves_it_and_mounts_it() -> None:
    """Reachability from a fresh process: the registry import registers the plane class and the
    builder mounts it from the knob."""
    code = (
        "from spectramr.data.chain.registry import get_transform\n"
        "from spectramr.data.chain.chain_config import TransformChainConfig\n"
        "from spectramr.data.chain.chain_plan import build_transform_chain\n"
        "cls = get_transform('coil_whitening').cls\n"
        "cfg = TransformChainConfig(patch_size=(6, 10, 1), acceleration=1, "
        "dataset_type='m4raw', coil_whitening_enabled=True)\n"
        "chain = build_transform_chain(cfg, 'val')\n"
        "print(sum(isinstance(t, cls) for t in chain.transforms))\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(_SRC), os.environ.get("PYTHONPATH", "")) if p), "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"}
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == "1"


def test_whitened_maps_have_unit_coil_rss() -> None:
    """The maps the loader serves keep the unit-RSS convention of the estimated maps."""
    out = CoilWhitening(source="committed", dataset_type="m4raw")(_full_subject())
    rss = out["sensitivity_complex"].data.abs().pow(2).sum(dim=0)
    torch.testing.assert_close(rss, torch.ones_like(rss), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out["sensitivity"].data.pow(2).sum(dim=0), rss)
