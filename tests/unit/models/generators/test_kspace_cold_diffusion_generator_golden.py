"""Characterisation goldens for ``KSpaceColdDiffusionGenerator`` ahead of its split (wave 4).

For the default backbone and three others that build tiny on CPU this pins:

* the ``state_dict`` key set and shapes, exactly: the checkpoint contract, so a split
  that renames or re-nests a submodule fails here;
* the eval forward, the eval forward through data consistency, and the train-mode
  ``(post_dc, pre_dc)`` pair.

Weights are filled per parameter name from a CRC32 seed after the build, never from the
global RNG during it, so a split that only reorders construction leaves them unchanged.
Regenerate with ``SPECTRAMR_REGEN_GOLDEN=1`` only for an intended behaviour change.

The second half pins what a pure reorder of the build would leave invisible: the ordered
``state_dict`` and parameter lists, the init RNG draw order, the pure-k-space U-Net build,
a two-step ``cold_mri`` sample and the order of the load-state-dict pre-hooks.
"""

from __future__ import annotations

import zlib
from typing import Any

import pytest
import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators.kspace_cold_diffusion_generator import (
    KSpaceColdDiffusionGenerator,
)
from tests.fixtures.golden_compare import check_golden, golden_mismatch, tensor_digest

H = W = 32
T = 4

#: Built without ``backbone_type``, so the golden pins whatever the default is (``unet`` today).
DEFAULT = "default"

#: Tiny builds, one per backbone, taken from the generator's own unit tests.
BUILDS: dict[str, dict] = {
    DEFAULT: {
        "in_channels": 2,
        "condition_with_smaps": False,
        "attention_type": "none",
    },
    "complex_unet": {
        "in_channels": 4,
        "condition_with_smaps": False,
        "attention_type": "none",
        "kspace_log_scaled": False,
    },
    "kspace_former": {
        "in_channels": 8,
        "condition_with_smaps": False,
        "attention_type": "none",
        "backbone": {
            "type": "kspace_former",
            "params": {"num_layers": 1, "num_heads": 2, "patch_size": 4, "stem_channels": 16},
        },
        "image_size": H,
        "sampling_steps": 2,
    },
    "diff_varnet": {"in_channels": 4, "force_pure_kspace": False},
}

#: Backbones that run their own DC: an eval forward without a measurement is refused.
_INTERNAL_DC = frozenset({"diff_varnet"})


def _build(backbone: str) -> KSpaceColdDiffusionGenerator:
    kw = dict(BUILDS[backbone])
    channels = kw["in_channels"]
    if backbone != DEFAULT and "backbone" not in kw:
        kw["backbone"] = {"type": backbone}
    model = KSpaceColdDiffusionGenerator(
        out_channels=channels,
        base_channels=8,
        num_layers=2,
        timesteps=T,
        **kw,
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            gen = torch.Generator().manual_seed(zlib.crc32(name.encode()))
            param.copy_(0.05 * torch.randn(param.shape, generator=gen))
    return model


def _inputs(channels: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(2, channels, H, W, generator=gen)
    mask = torch.zeros(2, 1, H, W)
    mask[..., ::2] = 1.0
    mask[..., W // 2 - 2 : W // 2 + 2] = 1.0
    return x, mask, torch.tensor([1, T - 1])


def _first(out):
    return out[0] if isinstance(out, tuple) else out


def _record(backbone: str) -> dict:
    model = _build(backbone)
    channels = BUILDS[backbone]["in_channels"]
    x, mask, t = _inputs(channels)
    measured = {"kspace_measured": x * mask, "mask": mask}
    record: dict = {
        "state_dict": {k: list(v.shape) for k, v in model.state_dict().items()},
        "num_parameters": sum(p.numel() for p in model.parameters()),
    }
    model.eval()
    with torch.no_grad():
        torch.manual_seed(0)
        record["eval_forward"] = (
            None
            if backbone in _INTERNAL_DC
            else tensor_digest(_first(model(x, timesteps=t, mask=mask, generator_dc=False)))
        )
        torch.manual_seed(0)
        record["eval_forward_dc"] = tensor_digest(_first(model(x, timesteps=t, **measured)))
        model.train()
        torch.manual_seed(0)
        out = model(x, timesteps=t, **measured)
    pair = out if isinstance(out, tuple) else (out,)
    record["train_forward"] = [None if o is None else tensor_digest(o) for o in pair]
    return record


@pytest.mark.parametrize("backbone", sorted(BUILDS))
def test_generator_matches_the_golden(backbone: str) -> None:
    check_golden(f"generators/kspace_cold_diffusion_{backbone}.json", _record(backbone))


def test_the_golden_goes_red_on_a_renamed_submodule_or_a_changed_output() -> None:
    """Rule 15: a renamed state_dict key and a 1e-4 change of the output are both caught."""
    record = _record(DEFAULT)
    path = f"generators/kspace_cold_diffusion_{DEFAULT}.json"
    renamed = dict(record)
    renamed["state_dict"] = {
        k.replace(".", "._moved.", 1): v for k, v in record["state_dict"].items()
    }
    assert golden_mismatch(path, renamed)
    shifted = dict(record)
    shifted["eval_forward"] = dict(
        record["eval_forward"], abs_sum=record["eval_forward"]["abs_sum"] * 1.0001
    )
    assert golden_mismatch(path, shifted)


def _unseeded_build(backbone: str) -> KSpaceColdDiffusionGenerator:
    kw = dict(BUILDS[backbone])
    channels = kw["in_channels"]
    if backbone != DEFAULT and "backbone" not in kw:
        kw["backbone"] = {"type": backbone}
    return KSpaceColdDiffusionGenerator(
        out_channels=channels, base_channels=8, num_layers=2, timesteps=T, **kw
    )


@pytest.mark.parametrize("backbone", sorted(BUILDS))
def test_the_ordered_state_dict_keys_and_parameter_order_are_pinned(backbone: str) -> None:
    """Optimizer state is indexed by parameter order, so the order is the contract."""
    model = _unseeded_build(backbone)
    record = {
        "state_dict_keys": list(model.state_dict()),
        "parameter_names": [n for n, _ in model.named_parameters()],
    }
    check_golden(f"generators/kspace_cold_diffusion_order_{backbone}.json", record)


def test_the_order_golden_goes_red_when_two_submodules_swap() -> None:
    """Rule 15: a key-set comparison would pass a reorder; the ordered list does not."""
    keys = list(_unseeded_build(DEFAULT).state_dict())
    path = f"generators/kspace_cold_diffusion_order_{DEFAULT}.json"
    swapped = keys[:]
    swapped[0], swapped[-1] = swapped[-1], swapped[0]
    params = [n for n, _ in _unseeded_build(DEFAULT).named_parameters()]
    assert golden_mismatch(path, {"state_dict_keys": swapped, "parameter_names": params})
    assert not golden_mismatch(path, {"state_dict_keys": keys, "parameter_names": params})


def _init_record(backbone: str) -> dict[str, Any]:
    torch.manual_seed(0)
    model = _unseeded_build(backbone)
    flat = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    return {"count": int(flat.numel()), "digest": tensor_digest(flat)}


@pytest.mark.parametrize("backbone", sorted(BUILDS))
def test_default_init_digest_under_manual_seed(backbone: str) -> None:
    """The refilled golden cannot see an RNG draw-order change; the raw init can."""
    check_golden(f"generators/kspace_cold_diffusion_init_{backbone}.json", _init_record(backbone))


def test_the_init_digest_goes_red_when_the_draw_order_changes() -> None:
    path = f"generators/kspace_cold_diffusion_init_{DEFAULT}.json"
    torch.manual_seed(0)
    torch.rand(1)
    model = _unseeded_build(DEFAULT)
    flat = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    assert golden_mismatch(path, {"count": int(flat.numel()), "digest": tensor_digest(flat)})


_PURE = {
    "in_channels": 4,
    "out_channels": 4,
    "base_channels": 8,
    "num_layers": 2,
    "timesteps": T,
    "backbone": {"type": "unet"},
    "force_pure_kspace": True,
    "attention_type": "none",
    "condition_with_smaps": False,
    "activation": "complex",
}


def test_pure_kspace_unet_build_and_forward() -> None:
    """``unet`` + ``force_pure_kspace`` builds ``PureKSpaceUNet``: 415 arms, no other pin."""
    from spectramr.models.generators.kspace_cold_diffusion_generator import PureKSpaceUNet

    model = KSpaceColdDiffusionGenerator(**_PURE)
    assert isinstance(model.backbone, PureKSpaceUNet)
    with torch.no_grad():
        for name, param in model.named_parameters():
            gen = torch.Generator().manual_seed(zlib.crc32(name.encode()))
            param.copy_(0.05 * torch.randn(param.shape, generator=gen))
    x, mask, t = _inputs(4)
    measured = {"kspace_measured": x * mask, "mask": mask}
    record: dict[str, Any] = {
        "state_dict_keys": list(model.state_dict()),
        "shapes": [list(v.shape) for v in model.state_dict().values()],
    }
    model.eval()
    with torch.no_grad():
        record["eval_forward"] = tensor_digest(_first(model(x, timesteps=t, **measured)))
        model.train()
        out = model(x, timesteps=t, **measured)
    pair = out if isinstance(out, tuple) else (out,)
    record["train_forward"] = [None if o is None else tensor_digest(o) for o in pair]
    check_golden("generators/kspace_cold_diffusion_pure_unet.json", record)


def test_cold_mri_sample_two_steps() -> None:
    """``sample()`` with the ``cold_mri`` sampler, two steps, fixed seed."""
    model = KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=8,
        num_layers=2,
        timesteps=T,
        attention_type="none",
        process_type="cold_diffusion",
        kspace_log_scaled=False,
        condition_with_smaps=False,
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            gen = torch.Generator().manual_seed(zlib.crc32(name.encode()))
            param.copy_(0.05 * torch.randn(param.shape, generator=gen))
    model.eval()
    x, mask, _ = _inputs(2)
    with torch.no_grad():
        torch.manual_seed(0)
        out = model.sample(measurement=x * mask, mask=mask, inference_timesteps=2)
    stats = model.last_reverse_stats
    record = {
        "output": tensor_digest(out),
        "stats": {k: v for k, v in stats.items() if isinstance(v, (int, float, str, bool))},
    }
    check_golden("generators/kspace_cold_diffusion_sample_two_steps.json", record)


def _violating_state(model: KSpaceColdDiffusionGenerator, broken: set[str]) -> dict:
    sd = dict(model.state_dict())
    if "scale" in broken:
        del sd["timestep_embedding_scale_unit_interval"]
        sd["timestep_embedding_scale_integer"] = torch.zeros(0)
    if "arch" in broken:
        sd["kspace_generator_arch_version"] = torch.tensor(1)
    if "residual" in broken:
        sd.pop("output_residual_none", None)
        sd["output_residual_input"] = torch.zeros(0)
    if "units" in broken:
        del sd["network_kspace_units_none"]
        sd["network_kspace_units_noise"] = torch.zeros(0)
    return sd


@pytest.mark.parametrize(
    ("broken", "first"),
    [
        ({"scale", "arch", "residual", "units"}, "timestep_embedding_scale"),
        ({"arch", "residual", "units"}, "architecture v1"),
        ({"residual", "units"}, "output_residual"),
        ({"units"}, "network_kspace_units"),
    ],
)
def test_load_state_dict_pre_hook_order(broken: set[str], first: str) -> None:
    """Timestep-scale, arch-version, residual, network-units: the first violated one wins."""
    model = _unseeded_build(DEFAULT)
    with pytest.raises((ValueError, ConfigurationError)) as err:
        model.load_state_dict(_violating_state(model, broken))
    assert first in str(err.value)


def test_kspace_pad_window_matches_the_reference_formula() -> None:
    """``KSpacePad`` against a copy of the reference Tukey window, odd and even sizes."""
    import math

    import torch.nn.functional as F

    from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.crop_pad import KSpacePad

    def window(n: int, alpha: float) -> torch.Tensor:
        if n <= 1 or alpha <= 0:
            return torch.ones(n)
        if alpha >= 1:
            return torch.hann_window(n, periodic=n % 2 == 0)
        width = int(alpha * n / 2)
        if width < 1:
            return torch.ones(n)
        centre = n // 2
        w = torch.empty(n)
        for i in range(n):
            to_edge = min(i, 2 * centre - i)
            w[i] = 0.5 * (1 - math.cos(math.pi * min(to_edge / width, 1.0)))
        return w

    gen = torch.Generator().manual_seed(1)
    for alpha in (0.0, 0.25, 1.0):
        for n in (8, 9):
            x = torch.randn(1, 2, n, n, generator=gen)
            got = KSpacePad(scale_factor=2, taper_fraction=alpha)(x)
            w = window(n, alpha)
            weighted = x * torch.outer(w, w).view(1, 1, n, n)
            top = (2 * n) // 2 - n // 2
            left = top
            want = F.pad(weighted, (left, n - left, top, n - top)) * 2.0
            torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
