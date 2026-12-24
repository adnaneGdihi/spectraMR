"""SPEC-LIFECYCLE-001 D9: operator-consistent augmentation; the plants this PR satisfies are green."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.chain import registry as transform_registry
from spectramr.data.plane.project.operator_consistent_augmentation import (
    GridGroup,
    OperatorConsistentAugmentation,
)
from spectramr.data.plane_spec.stage_constants import AUGMENTATION_NAME
from spectramr.infrastructure.physics.fft_ops import sense_adjoint, sense_forward
from spectramr.infrastructure.physics.m4raw_noise_sampler import M4RawNoiseSampler

B, C, H, W = 1, 4, 16, 24  # non-square: H and W swapped anywhere shows


def _toy(seed: int = 0, h: int = H, w: int = W):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, 1, h, w, generator=g)
    smaps = torch.randn(B, C, h, w, dtype=torch.complex64, generator=g)
    smaps = smaps / smaps.abs().pow(2).sum(1, keepdim=True).sqrt()
    mask = torch.zeros(B, 1, h, w)
    mask[..., ::3] = 1  # lines along the phase-encode axis, dim -1
    return x, smaps, mask, g


def _stat(y, x, smaps, mask, sigma):
    resid = mask * (sense_forward(x, smaps, None) - y)
    n_omega = int(mask.sum().item())  # |Omega|: acquired (row, column) samples
    return float(resid.abs().pow(2).sum()) / (sigma**2 * n_omega * C), n_omega


def _noisy(x, smaps, mask, sigma, g):
    noise = sigma * torch.complex(*torch.randn(2, B, C, H, W, generator=g)) / 2**0.5
    return sense_forward(x, smaps, mask) + mask * noise


# --- characterization: green against the current code ------------------------------------


class _RecordingSimulator:
    def __init__(self):
        self.calls = []

    def __call__(self, image, **kwargs):
        self.calls.append(kwargs)
        return image, None, None






def test_sense_forward_round_trip_and_adjoint_on_a_toy():
    x, smaps, mask, g = _toy()
    k = sense_forward(x, smaps, None)
    back = sense_adjoint(k, smaps, None, normalize=True)
    assert torch.allclose(back.real, x, atol=1e-4) and back.imag.abs().max() < 1e-4
    y = torch.randn(B, C, H, W, dtype=torch.complex64, generator=g)
    lhs = torch.vdot(sense_forward(x, smaps, mask).flatten(), y.flatten())
    rhs = torch.vdot(x.to(torch.complex64).flatten(), sense_adjoint(y, smaps, mask).flatten())
    assert abs(lhs - rhs) / abs(lhs) < 1e-4


# --- declarations: green ----------------------------------------------------------------


def test_grid_group_holds_only_grid_exact_elements():
    assert {g.value for g in GridGroup} == {"flip_pe", "flip_ro", "rot90", "shift"}
    with pytest.raises(ValueError):
        GridGroup("rot_30")




def test_the_transform_declares_per_sample_seeded_and_validates_its_groups():
    assert OperatorConsistentAugmentation.RANDOMNESS == "train_only"  # train only, by user decision
    assert "per_sample_seeded" in transform_registry.RANDOMNESS_KINDS
    sampler = M4RawNoiseSampler()
    with pytest.raises(ValueError):
        OperatorConsistentAugmentation(["rot_30"], sampler, 0.1, pe_axis="W")
    with pytest.raises(ValueError):
        OperatorConsistentAugmentation([], sampler, 0.1, pe_axis="W")
    t = OperatorConsistentAugmentation(["flip_pe", GridGroup.SHIFT], sampler, 0.1, pe_axis="W")
    assert t.groups == (GridGroup.FLIP_PE, GridGroup.SHIFT)


def test_the_transform_is_reachable_from_a_cold_import_of_the_registry_alone():
    # Rewritten on purpose: the prototype was unmounted; D9 registers it (Part II).
    assert AUGMENTATION_NAME in transform_registry.list_transforms()
    code = (
        "import spectramr.data.chain.registry as t;"
        "t.list_transforms();"
        f"e = t.get_transform({AUGMENTATION_NAME!r});"
        "print(e.randomness, e.cls.__module__)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split()[-2:] == [
        "train_only",
        "spectramr.data.plane.project.operator_consistent_augmentation",
    ]


# --- the transform on a subject, and through the production chain builder -----------------


from spectramr.data.chain.chain_config import TransformChainConfig  # noqa: E402
from spectramr.data.chain.chain_plan import build_transform_chain  # noqa: E402
from spectramr.data.plane.project.coil_whitening import CoilWhitening  # noqa: E402
from spectramr.data.plane_spec.pe_layout import canonical_to_tio  # noqa: E402

pytestmark = pytest.mark.usefixtures("plane_draws")


SIGMA = 5.0  # raw units: sqrt(trace(Sigma)/C) of the committed M4Raw covariance is ~5.3


def _subject(seed: int = 0, extra: bool = False):
    """D=3 slices of an 8x10 plane, 4 coils; TorchIO layout (C, W=PE, H=RO, D), PE axis 'W'."""
    g = torch.Generator().manual_seed(seed)
    d, pe, ro = 3, 8, 10
    x = torch.randn(d, 1, pe, ro, generator=g)
    s = torch.randn(d, 4, pe, ro, dtype=torch.complex64, generator=g)
    s = s / s.abs().pow(2).sum(1, keepdim=True).sqrt()
    k = sense_forward(x, s, None)  # (D, C, PE, RO)
    ri = torch.view_as_real(canonical_to_tio(k.permute(1, 0, 2, 3).unsqueeze(0), "W"))
    kt = ri.permute(0, 4, 1, 2, 3).flatten(0, 1).contiguous()  # (2C, W, H, D)
    st = canonical_to_tio(s.permute(1, 0, 2, 3).unsqueeze(0), "W").contiguous()
    subject = tio.Subject(
        kspace=tio.ScalarImage(tensor=kt),
        sensitivity_complex=tio.ScalarImage(tensor=st),
        sensitivity=tio.ScalarImage(tensor=st.abs()),
        file_id="f0",
        slice_index=0,
    )
    if extra:
        subject.add_image(tio.ScalarImage(tensor=kt.clone()), "input")
    return subject, x, s


def _aug(groups=("flip_pe", "flip_ro", "shift"), **kw):
    return OperatorConsistentAugmentation(groups, None, SIGMA, pe_axis="W", run_seed=3, **kw)




def test_a_magnitude_beside_complex_maps_stays_the_exact_modulus():
    """M4Raw, preprocessed and ESPIRiT serve ``sensitivity`` as a modulus: unchanged behaviour."""
    out = _aug()(_subject()[0])
    assert not torch.is_complex(out["sensitivity"].data)
    assert torch.equal(out["sensitivity"].data, out["sensitivity_complex"].data.abs())




def test_the_draw_is_a_pure_function_of_the_sample_and_the_run_seed():
    a, b = _subject()[0], _subject()[0]
    assert torch.equal(_aug()(a)["kspace"].data, _aug()(b)["kspace"].data)
    other = _subject()[0]
    other["file_id"] = "f1"
    assert not torch.equal(_aug()(other)["kspace"].data, _aug()(_subject()[0])["kspace"].data)


def test_every_coil_image_must_be_declared_and_sigma_is_required():
    with pytest.raises(ValueError, match="old pose"):
        _aug()(_subject(extra=True)[0])
    declared = OperatorConsistentAugmentation(
        ["flip_pe"], None, SIGMA, pe_axis="W", kspace_keys=("kspace", "input"), run_seed=0
    )
    assert declared(_subject(extra=True)[0])["input"].data.shape == (8, 8, 10, 3)
    with pytest.raises(ValueError, match="sigma is required"):
        OperatorConsistentAugmentation(["flip_pe"], pe_axis="W")
    with pytest.raises(ValueError, match="pe_axis"):
        OperatorConsistentAugmentation(["flip_pe"], None, SIGMA, pe_axis="X")


def _chain_types(role, **kw):
    config = TransformChainConfig(
        patch_size=(8, 10, 1),
        acceleration=1,
        dataset_type="m4raw",
        coil_whitening_enabled=True,
        **kw,
    )
    return [type(t) for t in build_transform_chain(config, role).transforms]


def test_train_mounts_it_before_the_whitening_and_the_default_chain_is_unchanged():
    declared = [(AUGMENTATION_NAME, {"groups": ["flip_pe"], "sigma": SIGMA, "pe_axis": "W"})]
    role = "train"
    base = _chain_types(role)
    on = _chain_types(role, extra_transforms=declared)
    assert on.count(OperatorConsistentAugmentation) == 1
    assert on.index(OperatorConsistentAugmentation) < on.index(CoilWhitening)
    on.remove(OperatorConsistentAugmentation)
    assert on == base
    with pytest.raises(ValueError, match="may be declared once"):
        _chain_types(role, extra_transforms=declared * 2)


def test_the_val_chain_is_unchanged_when_the_augmentation_is_declared(caplog):
    declared = [
        (AUGMENTATION_NAME, {"groups": ["flip_pe"], "sigma": SIGMA, "pe_axis": "W"}),
        ("resolution_degradation", {"fractions": [0.5]}),
    ]
    role = "val"
    with caplog.at_level("INFO"):
        assert _chain_types(role, extra_transforms=declared) == _chain_types(role)
    assert "train chain only" in caplog.text


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("shape", [(1, 6, 5, 1), (3, 6, 5, 1), (3, 6, 5, 4)])
@pytest.mark.parametrize("strided", [False, True])
def test_channel_stack_matches_frozen_operator_consistent_expression(dtype, shape, strided):
    from spectramr.data.volume_types import complex_to_channel_stacked

    g = torch.Generator().manual_seed(0)
    x = torch.randn(*shape, 2, generator=g, dtype=torch.float32 if dtype == torch.complex64 else torch.float64)
    x = torch.view_as_complex(x.contiguous())
    if strided:
        x = x.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
        assert not x.is_contiguous() or x.shape[1] == 1
    old = torch.view_as_real(x).permute(0, 4, 1, 2, 3).flatten(0, 1).contiguous()
    new = complex_to_channel_stacked(x, dim=0)
    assert torch.equal(new, old)
    assert new.dtype == old.dtype and new.shape == old.shape
    assert new.data_ptr() != torch.view_as_real(x).data_ptr()


def test_a_continuous_rotation_is_refused():
    with pytest.raises(ValueError, match="not a valid GridGroup"):
        OperatorConsistentAugmentation(["rot_30"], None, 0.1, pe_axis="W")
