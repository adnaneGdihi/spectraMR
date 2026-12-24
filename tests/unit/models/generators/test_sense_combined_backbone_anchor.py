"""The anchor reference: y on the process's guaranteed ACS core, one tensor per measurement."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.blocks.attention_domains import complex_to_interleaved, interleaved_to_complex
from spectramr.models.generators import sense_combined_backbone as scb
from spectramr.models.generators.acs_box import centre_acs_box
from spectramr.models.generators.e2e_varnet_backbone import support_plane
from tests.unit.models.generators.test_sense_combined_backbone_production_path import (
    H,
    _full,
    _generator,
    _kspace_problem,
    _rel,
    _rung,
)


def _spy_anchor(monkeypatch) -> list[torch.Tensor]:
    seen: list[torch.Tensor] = []
    real = scb.anchor_map_phase

    def spy(maps, acs):
        seen.append(acs.clone())
        return real(maps, acs)

    monkeypatch.setattr(scb, "anchor_map_phase", spy)
    return seen


def _sample(gen, measured, mask, maps, *, steps: int | None = None) -> torch.Tensor:
    with torch.no_grad():
        out = gen.sample(measurement=measured, mask=mask, smaps=maps, inference_timesteps=steps)
    return out[0] if isinstance(out, tuple) else out


def _same_at_every_rung(seen: list[torch.Tensor]) -> bool:
    return len(seen) > 2 and all(torch.equal(a, seen[0]) for a in seen)


def _core(gen) -> torch.Tensor:
    return gen.kspace_process.guaranteed_core_plane((H, H), torch.device("cpu"))


def _run_through_dc_anchor(monkeypatch) -> None:
    """The c421aff7cc anchor box: the contiguous run through DC of the mask in hand."""
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator as G,
    )

    def sample_anchor(self, measurement, mask):
        return measurement * centre_acs_box(support_plane(mask))

    def bare_anchor(self, kwargs):
        stashed = getattr(self, "_current_anchor", None)
        if stashed is not None:
            return stashed
        return kwargs["kspace_measured"] * centre_acs_box(support_plane(kwargs["mask"]))

    monkeypatch.setattr(G, "_sample_anchor", sample_anchor)
    monkeypatch.setattr(G, "_anchor_kspace", bare_anchor)


def test_the_core_is_the_accelerators_and_every_rung_keeps_it() -> None:
    gen = _generator()
    core = _core(gen) > 0
    assert 0 < int(core[0, 0, 0].sum()) < H
    assert all(not bool((core & (_rung(gen, t) < 0.5)).any()) for t in range(gen.num_timesteps))


def test_the_anchor_is_identical_at_every_rung_of_the_reverse_loop(monkeypatch) -> None:
    gen = _generator()
    seen = _spy_anchor(monkeypatch)
    measured, mask, maps = _kspace_problem(4, t=gen.num_timesteps - 1, gen=gen)
    _sample(gen, measured, mask, maps, steps=gen.num_timesteps)
    assert _same_at_every_rung(seen)
    torch.testing.assert_close(seen[0], interleaved_to_complex(measured) * _core(gen))


def test_anchoring_on_the_rung_state_changes_the_anchor_across_rungs(monkeypatch) -> None:
    """PLANTED: the first anchor, fft2c(x_t) on the rung support's box, varies per rung."""
    real = scb.SenseCombinedBackbone.forward

    def old(self, x, timesteps=None, *, mask, smaps, anchor_kspace=None, **kw):
        state = fft2c(interleaved_to_complex(x.float())) * centre_acs_box(support_plane(mask))
        keep = {
            k: v for k, v in kw.items() if k in ("contrast_emb", "max_timesteps", "timestep_scale")
        }
        return real(self, x, timesteps, smaps=smaps, anchor_kspace=state, **keep)

    monkeypatch.setattr(scb.SenseCombinedBackbone, "forward", old)
    gen = _generator()
    seen = _spy_anchor(monkeypatch)
    measured, mask, maps = _kspace_problem(4, t=gen.num_timesteps - 1, gen=gen)
    _sample(gen, measured, mask, maps, steps=gen.num_timesteps)
    assert len(seen) > 2 and not _same_at_every_rung(seen)


def _anchors_over_head_wider_mask_and_every_rung(gen, monkeypatch) -> list[torch.Tensor]:
    seen = _spy_anchor(monkeypatch)
    full, maps = _full(4)
    head = _rung(gen, gen.num_timesteps - 1)
    wider = head.clone()
    wider[..., H // 2 - 4 : H // 2 + 4] = 1  # a deployment mask with a wider centre
    for mask in (head, wider):
        _sample(gen, full * mask, mask, maps, steps=2)
    for t in range(gen.num_timesteps):
        mask = _rung(gen, t)
        with torch.no_grad():
            gen(
                full * mask,
                timesteps=torch.tensor([t]),
                mask=mask,
                smaps=maps,
                kspace_measured=full * mask,
            )
    return seen


def test_the_anchor_box_is_one_box_for_head_wider_mask_and_every_rung(monkeypatch) -> None:
    gen = _generator()
    seen = _anchors_over_head_wider_mask_and_every_rung(gen, monkeypatch)
    assert len(seen) > gen.num_timesteps + 2 and _same_at_every_rung(seen)


def test_the_run_through_dc_box_differs_between_head_and_a_wider_mask(monkeypatch) -> None:
    """PLANTED: the c421aff7cc box follows the mask in hand, so a wider centre moves it."""
    _run_through_dc_anchor(monkeypatch)
    gen = _generator()
    seen = _anchors_over_head_wider_mask_and_every_rung(gen, monkeypatch)
    assert not _same_at_every_rung(seen)


def test_a_draw_whose_run_through_dc_box_is_wider_still_anchors_on_the_core(monkeypatch) -> None:
    """A dynamic draw keeps the core and may add the next line: the box grows, the anchor does not."""
    gen = _generator()
    core = _core(gen)
    lines = core[0, 0, 0] > 0
    edge = int(lines.nonzero().max()) + 1
    draw = core.clone()
    draw[..., edge] = 1
    assert int(centre_acs_box(draw)[0, 0, 0].sum()) == int(lines.sum()) + 1
    seen = _spy_anchor(monkeypatch)
    full, maps = _full(4)
    with torch.no_grad():
        gen(
            full * draw,
            timesteps=torch.tensor([3]),
            mask=draw,
            smaps=maps,
            kspace_measured=full * draw,
        )
    torch.testing.assert_close(seen[0], interleaved_to_complex(full) * core)


def test_a_mask_missing_a_core_line_fails_the_per_forward_check() -> None:
    """The backstop behind the load-time refusal."""
    gen = _generator()
    core = _core(gen)
    mask = _rung(gen, 0).clone()
    mask[..., int((core[0, 0, 0] > 0).nonzero().min())] = 0
    full, maps = _full(4)
    with pytest.raises(ValueError, match="core is not measured"), torch.no_grad():
        gen(
            full * mask,
            timesteps=torch.tensor([0]),
            mask=mask,
            smaps=maps,
            kspace_measured=full * mask,
        )


def test_permutation_equivariance_holds_at_every_reverse_step() -> None:
    gen = _generator()
    outputs: list[torch.Tensor] = []
    gen.backbone.backbone.register_forward_hook(lambda m, a, out: outputs.append(out.clone()))
    full, maps = _full(8)
    head = _rung(gen, gen.num_timesteps - 1)
    perm = torch.tensor([3, 0, 7, 5, 1, 6, 2, 4])
    k = interleaved_to_complex(full) * head
    base = _sample(gen, complex_to_interleaved(k), head, maps, steps=gen.num_timesteps)
    n = len(outputs)
    permuted = _sample(
        gen,
        complex_to_interleaved(k[:, perm]),
        head,
        maps[:, perm] * torch.exp(-1j * torch.angle(maps[:, perm][:, :1])),
        steps=gen.num_timesteps,
    )
    assert n > 2 and len(outputs) == 2 * n
    for a, b in zip(outputs[:n], outputs[n:], strict=True):
        assert _rel(interleaved_to_complex(b), interleaved_to_complex(a)[:, perm]) < 1e-4
    assert _rel(interleaved_to_complex(permuted), interleaved_to_complex(base)[:, perm]) < 1e-4


def test_sample_refuses_an_observation_mask_missing_the_core() -> None:
    gen = _generator()
    full, maps = _full(4)
    mask = _rung(gen, gen.num_timesteps - 1).clone()
    mask[..., int((_core(gen)[0, 0, 0] > 0).nonzero().min())] = 0
    with pytest.raises(ValueError, match="does not measure all of it"):
        _sample(gen, full * mask, mask, maps, steps=2)


def test_a_non_nested_cascade_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match=r"no guaranteed ACS core|enforce_nested: false"):
        _generator(acceleration_type="uniform_cartesian")


def test_a_line_family_without_a_mask_direction_is_refused_at_construction() -> None:
    """PLANTED: experiment_11_attention_none declares density_nested and no mask_direction."""
    with pytest.raises(ValueError, match="mask_direction"):
        _generator(mask_direction=None)


def test_a_bare_forward_without_the_measurement_raises() -> None:
    gen = _generator()
    measured, mask, maps = _kspace_problem(4)
    with pytest.raises(ValueError, match="kspace_measured= and mask="), torch.no_grad():
        gen(measured, timesteps=torch.tensor([3]), mask=mask, smaps=maps)


def test_a_box_less_acquisition_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="line mask"):
        _generator(acceleration_type="variable_density")


def test_a_log_scaled_bridge_decompresses_the_anchor_reference() -> None:
    from spectramr.data.normalization.kspace_log import compress_kspace_log

    bridge = _generator(kspace_log_scaled=True).backbone
    k = torch.randn(1, 8, H, H)
    out = bridge._linear_measurement({"anchor_kspace": compress_kspace_log(k, channel_dim=1)})
    torch.testing.assert_close(out["anchor_kspace"], k, rtol=1e-4, atol=1e-4)


def test_the_sample_anchor_does_not_outlive_its_reverse_loop() -> None:
    gen = _generator()
    measured, mask, maps = _kspace_problem(4, t=gen.num_timesteps - 1, gen=gen)
    _sample(gen, measured, mask, maps, steps=2)
    with pytest.raises(ValueError, match="kspace_measured= and mask="), torch.no_grad():
        gen(measured, timesteps=torch.tensor([3]), mask=mask, smaps=maps)


def test_the_constructor_judges_the_acquisition_config_it_builds_from() -> None:
    """The seat judges the ``acceleration_config`` the process builds from."""
    with pytest.raises(ValueError, match="line mask"):
        _generator(
            acceleration_type=None, acceleration_config={"acceleration_type": "variable_density"}
        )
    with pytest.raises(ValueError, match="declare the same sampling fact"):
        _generator(acceleration_config={"acceleration_type": "variable_density"})
