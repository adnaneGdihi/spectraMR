"""``ConcretePINNSensitivityStrategy``: the epoch-end sensitivity-map save seam.

Paired with ``infrastructure/training/strategies/pinn_strategy.py`` (non-negotiable 10).

``on_epoch_end`` stamps each saved coil-sensitivity map with the global step. It read
``getattr(self.env, "step", 0)``, and ``TrainingEnvironment`` is ``frozen=True`` with no
``step`` field -- so every map from every epoch was labelled step ``0`` and successive
saves wrote indistinguishable names (pitfall #16, #1937). The read is now
``resolve_loop_iteration(self)``, off the ``LoopState`` the training loop writes at
``training_loop.py`` each step.

The assertions below **observe the value arrive** at ``_save_sensitivity_maps`` rather
than inspecting the call site's source (non-negotiable 16), and probe with a step that
is neither ``0`` nor any schema default, so the pre-fix behaviour cannot satisfy them.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.pinn_strategy import (
    ConcretePINNSensitivityStrategy,
)

#: Neither the frozen read's 0 nor any schema default -- a coincident value would
#: make the assertion vacuous.
_LIVE_STEP = 1337


def _pinn(iteration: int | None, save_interval: int = 5) -> tuple[Any, list[dict[str, int]]]:
    """A strategy stitched with only what ``on_epoch_end`` touches, plus a spy.

    ``__new__`` skips the heavy SIREN/optimizer construction; the base
    ``on_epoch_end`` this override calls through to is a ``pass``.
    """
    s = ConcretePINNSensitivityStrategy.__new__(ConcretePINNSensitivityStrategy)
    s._csm_save_interval = save_interval
    # A real ``TrainingEnvironment`` stand-in: frozen, and carrying no ``step``.
    # Stitched deliberately so reverting this hook to the old
    # ``getattr(self.env, "step", 0)`` fails these tests on the ASSERTION
    # (0 != 1337) rather than on a missing attribute.
    s.env = SimpleNamespace(generator=None, losses={})
    if iteration is not None:
        s.loop_state = LoopState(iteration=iteration, epoch=7)
    calls: list[dict[str, int]] = []
    s._save_sensitivity_maps = lambda **kw: calls.append(dict(kw))
    return s, calls


@pytest.mark.unit
def test_epoch_end_stamps_the_live_iteration_not_a_frozen_zero() -> None:
    strategy, calls = _pinn(_LIVE_STEP)
    strategy.on_epoch_end(epoch=0, metrics={})
    assert calls == [{"epoch": 0, "step": _LIVE_STEP}], (
        "the saved sensitivity map must carry the live loop iteration; the frozen "
        'getattr(self.env, "step", 0) stamped every map step 0 (pitfall #16)'
    )


@pytest.mark.unit
def test_successive_saves_carry_distinguishable_steps() -> None:
    """The defect's user-visible symptom: two epochs, one filename stem.

    Both epochs are multiples of the interval, so both save; the *step* must differ.
    """
    strategy, calls = _pinn(100, save_interval=5)
    strategy.on_epoch_end(epoch=5, metrics={})
    strategy.loop_state.iteration = 900
    strategy.on_epoch_end(epoch=10, metrics={})
    steps = [c["step"] for c in calls]
    assert steps == [100, 900], f"steps must track the loop, got {steps}"
    assert len(set(steps)) == 2, "pre-fix both were 0 and the two saves collided"


@pytest.mark.unit
def test_no_save_off_the_interval() -> None:
    """The guard the step read sits behind still gates: epoch 3 of interval 5."""
    strategy, calls = _pinn(_LIVE_STEP, save_interval=5)
    strategy.on_epoch_end(epoch=3, metrics={})
    assert calls == []


@pytest.mark.unit
def test_a_strategy_without_loop_state_degrades_to_zero_rather_than_raising() -> None:
    """``resolve_loop_iteration`` is total: an unattached strategy still saves.

    Pinned so a future owner cannot make the seam raise on the lifecycle hook, which
    runs outside the step loop.
    """
    strategy, calls = _pinn(None)
    strategy.on_epoch_end(epoch=0, metrics={})
    assert calls == [{"epoch": 0, "step": 0}]


def test_validation_evaluates_the_losses_on_the_chained_target() -> None:
    """base.train_step fits the ``pre_loss_target`` output; validation passed the raw target."""
    import contextlib
    import types

    import torch

    s = ConcretePINNSensitivityStrategy.__new__(ConcretePINNSensitivityStrategy)
    gen = types.SimpleNamespace(eval=lambda: None, train=lambda: None)
    s.env = types.SimpleNamespace(generator=gen)
    s.config = types.SimpleNamespace(
        model=types.SimpleNamespace(model_domain="image", input_type="image"), adapters=None
    )
    s.__dict__["generator_model"] = gen
    s._unpack_batch = lambda batch: batch
    s.adapter_chains = {"pre_loss_target": [lambda t: t + 1.0]}
    s.snapshot_source = lambda phase: contextlib.nullcontext()
    s._capture_model_output = lambda **_: contextlib.nullcontext()
    seen = []
    s._compute_losses_impl = lambda **kw: seen.append(kw["target_batch"].clone()) or {}
    x = torch.rand(1, 2, 8, 8)
    assert s.validation_step(x, x.clone()) == {}
    assert torch.equal(seen[0], x + 1.0)


def _weights(**pinn: Any) -> ConcretePINNSensitivityStrategy:
    from spectramr.config.schemas.loss import PINNLossesConfig

    from types import SimpleNamespace

    from spectramr.config.schemas.loss import LossConfigSchema

    s = ConcretePINNSensitivityStrategy.__new__(ConcretePINNSensitivityStrategy)
    s.pinn_losses_cfg = PINNLossesConfig(**pinn)
    s.config = SimpleNamespace(losses=LossConfigSchema(pinn=pinn))
    return s


@pytest.mark.unit
def test_a_disabled_term_trains_at_zero_and_an_enabled_one_at_its_lambda() -> None:
    s = _weights(enable_pde=True, lambda_pde=0.3, enable_magnitude_tv=False, lambda_magnitude_tv=5.0)
    assert s._enabled_weight("pde") == 0.3
    assert s._enabled_weight("magnitude_tv") == 0.0


def _listed(
    entries: list[dict[str, Any]], *, no_pinn: bool = False, **pinn: Any
) -> ConcretePINNSensitivityStrategy:
    from spectramr.config.schemas.loss import LossConfigSchema, PINNLossesConfig

    s = ConcretePINNSensitivityStrategy.__new__(ConcretePINNSensitivityStrategy)
    s.pinn_losses_cfg = None if no_pinn else PINNLossesConfig(**pinn)
    losses = LossConfigSchema(
        pinn=None if no_pinn else pinn, image_losses=entries, policy={"output_domain": "image"}
    )
    s.config = SimpleNamespace(losses=losses)
    return s


@pytest.mark.unit
@pytest.mark.parametrize(
    ("term", "name"),
    [
        ("pde", "helmholtz_pde"),
        ("pinn_dc", "data_consistency"),
        ("magnitude_tv", "magnitude_tv"),
        ("unit_norm_coil", "unit_norm_coil"),
    ],
)
def test_a_list_entry_named_by_the_table_declares_the_weight(term: str, name: str) -> None:
    s = _listed([{"name": name, "weight": 0.25}], **{f"enable_{term}": True})
    assert s._enabled_weight(term) == 0.25


@pytest.mark.unit
def test_a_list_entry_under_the_strategy_spelling_does_not_declare_the_pde_weight() -> None:
    s = _listed([{"name": "pde", "weight": 0.25}], enable_pde=True)
    with pytest.raises(ValueError, match="helmholtz_pde"):
        s._enabled_weight("pde")


@pytest.mark.unit
def test_a_lambda_and_a_list_entry_at_different_weights_raise() -> None:
    from spectramr.domain.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError):
        _listed(
            [{"name": "helmholtz_pde", "weight": 0.5}], enable_pde=True, lambda_pde=0.3
        )._enabled_weight("pde")


@pytest.mark.unit
@pytest.mark.parametrize("name", ["helmholtz_pde", "data_consistency"])
def test_a_list_entry_alone_enables_the_term_without_losses_pinn(name: str) -> None:
    term = "pde" if name == "helmholtz_pde" else "pinn_dc"
    assert _listed([{"name": name, "weight": 0.4}], no_pinn=True)._enabled_weight(term) == 0.4
    assert _listed([{"name": name, "weight": 0.4}])._enabled_weight(term) == 0.4


@pytest.mark.unit
def test_a_disabled_list_entry_does_not_enable_the_term() -> None:
    entries = [{"name": "magnitude_tv", "weight": 0.4, "enabled": False}]
    assert _listed(entries, no_pinn=True)._enabled_weight("magnitude_tv") == 0.0


@pytest.mark.unit
@pytest.mark.parametrize("flag", [False, True])
def test_an_explicit_flag_that_contradicts_the_list_entry_raises(flag: bool) -> None:
    entry = {"name": "unit_norm_coil", "weight": 0.4, "enabled": flag is False}
    with pytest.raises(ValueError, match="contradicts"):
        _listed([entry], enable_unit_norm_coil=flag)._enabled_weight("unit_norm_coil")


@pytest.mark.unit
def test_no_declaration_at_all_leaves_every_term_off() -> None:
    s = _listed([], no_pinn=True)
    assert [s._enabled_weight(t) for t in ("pde", "pinn_dc", "magnitude_tv", "unit_norm_coil")] == [0.0] * 4


@pytest.mark.unit
def test_an_enabled_term_without_a_declared_lambda_raises() -> None:
    with pytest.raises(ValueError, match=r"losses\.pinn\.lambda_pinn_dc"):
        _weights(enable_pinn_dc=True)._enabled_weight("pinn_dc")


@pytest.mark.unit
def test_the_patch_plan_import_resolves_to_the_plane_spec_owner() -> None:
    from spectramr.data.plane_spec.patch_plan import declared_patch_size
    from spectramr.infrastructure.training.strategies import pinn_strategy

    assert pinn_strategy.declared_patch_size is declared_patch_size


@pytest.mark.unit
def test_a_lambda_and_a_data_consistency_entry_at_different_weights_raise() -> None:
    s = _listed([{"name": "data_consistency", "weight": 0.5}], lambda_pinn_dc=0.2)
    with pytest.raises(ValueError, match="different weights"):
        s._enabled_weight("pinn_dc")
    assert _listed([{"name": "data_consistency", "weight": 0.5}], lambda_pinn_dc=0.5)._enabled_weight("pinn_dc") == 0.5


def _old_png(tensor, path, colormap=None) -> None:
    """The retired Pillow write of ``_save_map_as_png``: the pixels the native PNG must equal."""
    import matplotlib.cm as cm
    import numpy as np
    from PIL import Image

    arr = tensor.float().numpy()
    vmin, vmax = float(arr.min()), float(arr.max())
    arr = (arr - vmin) / (vmax - vmin) if vmax - vmin > 1e-8 else np.zeros_like(arr)
    if colormap == "hsv":
        img = Image.fromarray((cm.hsv(arr)[:, :, :3] * 255).astype(np.uint8))
    else:
        img = Image.fromarray((arr * 255).astype(np.uint8), mode="L")
    img.save(path)


@pytest.mark.differential
def test_saved_maps_equal_the_retired_pillow_and_torch_save_output(tmp_path) -> None:
    import numpy as np
    import torch
    from PIL import Image

    h, w, coils = 6, 5, 2
    s = ConcretePINNSensitivityStrategy.__new__(ConcretePINNSensitivityStrategy)
    gen = torch.Generator().manual_seed(0)
    s_r, s_i = torch.randn(h * w, coils, generator=gen), torch.randn(h * w, coils, generator=gen)
    s.model = type("M", (), {"eval": lambda self: None, "train": lambda self: None,
                             "__call__": lambda self, c: (s_r, s_i)})()  # fmt: skip
    s.coords_full, s.H, s.W, s.num_coils = torch.zeros(h * w, 2), h, w, coils
    s._csm_output_dir = tmp_path
    s._log_maps_to_tensorboard = lambda *a: None
    s._save_sensitivity_maps(epoch=1, step=2)

    sc = torch.complex(s_r.view(h, w, coils).permute(2, 0, 1), s_i.view(h, w, coils).permute(2, 0, 1))
    got = torch.load(tmp_path / "sensitivity_maps_epoch0001_step000002.pt", weights_only=True)
    want = {"complex": sc, "magnitude": sc.abs(), "phase": sc.angle()}
    assert list(got) == list(want)
    assert all(got[k].dtype == want[k].dtype and torch.equal(got[k], want[k]) for k in want)
    epoch_dir = tmp_path / "epoch0001_step000002"
    for name, t, cmap in [("magnitude_coil1", sc.abs()[1], None), ("phase_coil0", sc.angle()[0], "hsv"),
                          ("rss_combined", sc.abs().pow(2).sum(0).sqrt(), None)]:  # fmt: skip
        _old_png(t, tmp_path / "old.png", cmap)
        with Image.open(epoch_dir / f"{name}.png") as a, Image.open(tmp_path / "old.png") as b:
            assert a.mode == b.mode and np.array_equal(np.asarray(a), np.asarray(b)), name


_ALL_TERMS_LISTED = [
    {"name": "helmholtz_pde", "weight": 0.1},
    {"name": "data_consistency", "weight": 1.0},
    {"name": "magnitude_tv", "weight": 0.001},
    {"name": "unit_norm_coil", "weight": 10.0},
]
_ALL_TERMS_BY_LAMBDA = {
    "enable_pde": True, "lambda_pde": 0.1, "enable_pinn_dc": True, "lambda_pinn_dc": 1.0,
    "enable_magnitude_tv": True, "lambda_magnitude_tv": 0.001,
    "enable_unit_norm_coil": True, "lambda_unit_norm_coil": 10.0,
}


@pytest.mark.unit
@pytest.mark.parametrize(
    "strategy",
    [
        pytest.param(lambda: _listed(_ALL_TERMS_LISTED, no_pinn=True), id="list_entries"),
        pytest.param(lambda: _weights(**_ALL_TERMS_BY_LAMBDA), id="losses_pinn_lambdas"),
    ],
)
def test_every_inline_term_has_a_weight_key_and_every_weight_key_an_inline_term(strategy) -> None:
    """Each declared weight is read by one inline term, and each inline term reads a declared weight."""
    from spectramr.infrastructure.training.strategies.loss_folding import (
        declared_inline_losses,
        declared_loss_weights,
    )
    from spectramr.infrastructure.training.strategies.pinn_terms import TABLE_NAME, weight_keys

    s = strategy()
    weights = declared_loss_weights(s.config)
    keys = {key: TABLE_NAME[t] for t, key in weight_keys(s.config.losses).items()}
    assert set(keys) == set(weights)
    assert set(keys.values()) == declared_inline_losses(ConcretePINNSensitivityStrategy)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("strategy", "scheduled"),
    [
        (lambda: _weights(enable_pinn_dc=True, lambda_pinn_dc=0.5), "pinn_dc"),
        (lambda: _listed([{"name": "data_consistency", "weight": 0.5}], no_pinn=True), "data_consistency"),
    ],
)
def test_a_schedule_on_the_declared_dc_key_reaches_the_dc_weight(strategy, scheduled: str) -> None:
    """A lambda-declared DC weight is keyed ``pinn_dc``; the live read looked up ``data_consistency``."""
    from spectramr.infrastructure.training.strategies.pinn_terms import weight_keys

    s = strategy()
    s._weight_keys = weight_keys(s.config.losses)
    s.loop_state = LoopState(iteration=10, epoch=0)
    s.loop_state.loss_weight_overrides = {scheduled: 2.0}
    assert s._live_weight("pinn_dc", s._enabled_weight("pinn_dc")) == 2.0


def test_the_csm_arm_builds_its_losses_and_matches_its_coils() -> None:
    """The arm declared three terms under ``losses.pinn``, which the loss builder refuses, and
    one virtual coil for a network that emits four maps."""
    from pathlib import Path

    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.builders.loss_builder import LossBuilder
    from spectramr.infrastructure.training.strategies.pinn_strategy import (
        ConcretePINNSensitivityStrategy,
    )

    arm = "experiments/inprogress/physics_driven/experiment_pinn_csm_estimation.yaml"
    config = TrainingSettings.from_yaml(str(Path(__file__).resolve().parents[5] / arm))
    LossBuilder(config, "cpu").build_reconstruction_losses().validate().build()
    assert config.model.model_kwargs["out_features"] == 2 * config.data.coils.num_virtual_coils
    assert ConcretePINNSensitivityStrategy.target_width_guard_deferral(config) is not None
