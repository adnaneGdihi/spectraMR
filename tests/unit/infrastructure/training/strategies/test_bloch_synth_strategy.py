"""Tests for BlochSynthesisStrategy (MICCAI MRIxFields2026, idea 2.1).

White-box: the full pipeline is exercised by the Tier-2 audit probe; here we pin the
inline objective (source-consistency + dispersion-prior + seg-consistency) and the
load-bearing claim that its weights are driven by the loss_schedule curriculum via
``loop_state.loss_weight_overrides``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.bloch_synth_strategy import (
    BlochSynthesisStrategy,
    _IntensitySoftSegmenter,
)
from spectramr.models.generators.relaxometry_encoder import RelaxometryEncoder
from spectramr.models.losses.bloch_synth_losses import (
    BlochSourceConsistencyLoss,
    DispersionPriorLoss,
)
from spectramr.models.losses.dice_anatomy_loss import SegmentationDiceLoss
from tests.utils.weight_table_stub import weight_table


def test_intensity_soft_segmenter_shape() -> None:
    seg = _IntensitySoftSegmenter(n_classes=6)
    logits = seg(torch.rand(2, 1, 8, 8))
    assert logits.shape == (2, 6, 8, 8)


def _make_strategy(seg_weight: float = 0.05) -> BlochSynthesisStrategy:
    s = object.__new__(BlochSynthesisStrategy)
    s.device = torch.device("cpu")
    s._source_consistency_weight = 1.0
    s._seg_consistency_weight = seg_weight
    s._dispersion_prior_weight = 0.1
    s._residual_weight = 0.25
    s._segmenter_backend = "label_dice"
    s._segmenter = _IntensitySoftSegmenter()
    s._source_loss = BlochSourceConsistencyLoss(weight=1.0)
    s._dispersion_prior = DispersionPriorLoss(weight=1.0)
    s._seg_loss = SegmentationDiceLoss(require_segmenter=True)
    s.last_dispersion_beta = None
    s.loop_state = LoopState()
    s._loss_weight_table = weight_table({"l1": 1.0})  # the inline paired term
    gen = RelaxometryEncoder(in_channels=3)
    s.env = SimpleNamespace(generator=gen, losses={})
    s.config = SimpleNamespace(
        training=SimpleNamespace(enforce_output_range=False),
        losses=SimpleNamespace(image_losses=[], kspace_losses=[], complex_losses=[]),
    )
    return s


def _batch():
    return {
        "input": torch.rand(2, 3, 24, 24),
        "target": torch.rand(2, 1, 24, 24),
        "field_strength": torch.tensor([0.1, 1.5]),
        "field_strength_target": torch.tensor([7.0, 7.0]),
    }


def test_inline_terms_present_and_finite() -> None:
    s = _make_strategy()
    out = s._compute_losses_impl(input_batch=_batch())
    assert torch.isfinite(out["g_total_loss"])
    for k in (
        "loss_bloch_source_consistency",
        "loss_dispersion_prior",
        "loss_seg_consistency",
    ):
        assert k in out
    assert s.last_dispersion_beta is not None


def test_seg_omitted_when_weight_zero() -> None:
    s = _make_strategy(seg_weight=0.0)
    out = s._compute_losses_impl(input_batch=_batch())
    assert "loss_seg_consistency" not in out


def test_curriculum_override_drives_seg_weight() -> None:
    """A loss_schedule override on 'seg_consistency' changes the objective (the model
    is unchanged between calls, so only the weight differs)."""
    s = _make_strategy()
    batch = _batch()

    s.loop_state.loss_weight_overrides = {}
    total_base = float(s._compute_losses_impl(input_batch=batch)["g_total_loss"])

    s.loop_state.loss_weight_overrides = {"seg_consistency": 5.0}
    total_hi = float(s._compute_losses_impl(input_batch=batch)["g_total_loss"])

    assert total_hi > total_base


def test_missing_target_field_raises() -> None:
    s = _make_strategy()
    bad = _batch()
    del bad["field_strength_target"]
    with pytest.raises(ValueError, match="field_strength_target"):
        s._compute_losses_impl(input_batch=bad)


def test_validation_forward_uses_training_residual_weight() -> None:
    # Regression: validation must blend the opaque residual at residual_weight (0.25),
    # matching training, NOT the model.forward default of 1.0 (else checkpoints misrank).
    s = _make_strategy()
    assert s._residual_weight == 0.25
    x = torch.rand(2, 3, 24, 24)
    bc = {"input": x, "field_strength_target": torch.tensor([7.0, 7.0])}
    y = s._validation_forward(x, bc)

    gen = s.env.generator
    params = gen.predict_parameters(x)
    y_det = gen.render(params, torch.tensor([7.0, 7.0]))
    resid = gen.opaque_residual(y_det, x)
    expected = (y_det + 0.25 * resid).clamp(0.0, 1.0)
    assert torch.allclose(y, expected, atol=1e-6)
    # ... and it differs from the weight-1.0 model.forward()
    y_full = gen(x, field_strength=torch.tensor([7.0, 7.0]))
    assert not torch.allclose(y, y_full)


def test_validation_forward_requires_target_field() -> None:
    s = _make_strategy()
    with pytest.raises(ValueError, match="field_strength_target"):
        s._validation_forward(torch.rand(2, 3, 8, 8), {"input": torch.rand(2, 3, 8, 8)})


# --- curriculum resolvability (#13b) -----------------------------------------
# The `ramp_seg_consistency` rule used to target `seg_consistency`, a strategy-local
# alias the loss-weight SSOT cannot resolve — the same defect that killed
# field_cocycle_anyfield, latent here because both bloch arms were NOT-IN-RUN when it
# was found. `segmentation_dice` is the registered name the strategy also accepts.


def test_segmentation_dice_declared_as_inline_managed() -> None:
    from spectramr.infrastructure.training.strategies.bloch_synth_strategy import (
        BlochSynthesisStrategy,
    )
    from spectramr.infrastructure.training.strategies.loss_folding import (
        declared_inline_losses,
    )

    inline = declared_inline_losses(BlochSynthesisStrategy)
    assert inline is not None and "segmentation_dice" in inline
    # Declaring it on image_losses must not make the fold apply it a second time.
    assert BlochSynthesisStrategy.folds_image_losses is True


def test_seg_consistency_alias_does_not_canonicalise_to_the_registered_name() -> None:
    """Why the rule had to be retargeted rather than the alias declared."""
    from spectramr.models.losses.weights import canonical_loss_name

    assert canonical_loss_name("seg_consistency") != canonical_loss_name("segmentation_dice")


def test_paired_l1_follows_its_declared_weight() -> None:
    from tests.utils.weight_table_stub import weight_table

    s = _make_strategy(seg_weight=0.0)
    batch = _batch()
    s._loss_weight_table = weight_table({"l1": 1.0})
    one = s._compute_losses_impl(input_batch=batch)
    s._loss_weight_table = weight_table({"l1": 3.0})
    three = s._compute_losses_impl(input_batch=batch)
    gap = float(three["g_total_loss"] - one["g_total_loss"])
    assert gap == pytest.approx(2.0 * float(one["loss_paired"]), rel=1e-4)


def _seg_for(entry_kwargs: dict, segmenter: object | None = object()):
    from spectramr.config.schemas.loss import LossComponentConfig, LossConfigSchema

    s = object.__new__(BlochSynthesisStrategy)
    s.device = torch.device("cpu")
    s._segmenter = segmenter
    entry = LossComponentConfig(name="segmentation_dice", weight=0.5, kwargs=entry_kwargs)
    s.config = SimpleNamespace(
        losses=LossConfigSchema(policy={"output_domain": "image"}, image_losses=[entry])
    )
    return s._build_seg_loss()


def test_segmentation_dice_entry_kwargs_reach_the_built_loss() -> None:
    assert "segmentation_dice" in BlochSynthesisStrategy.routed_loss_kwargs
    built = _seg_for({"smooth": 1e-2, "ignore_background": False})
    assert (built.smooth, built.ignore_background) == (1e-2, False)
    assert _seg_for({}).require_segmenter is True
    assert _seg_for({}, segmenter=None).require_segmenter is False


def test_segmentation_dice_entry_cannot_override_require_segmenter() -> None:
    with pytest.raises(Exception, match="require_segmenter"):
        _seg_for({"require_segmenter": False})
