"""Tests for ReconstructionTrainingStrategy's loss-folding seam.

Scoped deliberately: the strategy's forward/backward path is exercised end-to-end by
the Tier-2 audit probe and by the per-paradigm strategy tests. What is pinned here is
the ``inline_losses`` declaration — the Open-Closed hook a subclass uses to declare
which registered losses it computes inline, so that declaring those losses on
``losses.image_losses`` (the only surface ``LossScheduleController`` can resolve a
curriculum rule's base weight from) does not silently double-count them.
"""

from __future__ import annotations

import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.loss_folding import (
    declared_inline_losses,
)
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)


def test_base_strategy_owns_nothing_inline_and_folds_everything() -> None:
    """The base recon strategy computes every declared entry through the builder but pinn."""
    assert ReconstructionTrainingStrategy.inline_losses == frozenset({"pinn"})
    assert ReconstructionTrainingStrategy.folds_image_losses is True


def test_an_undeclared_subclass_inherits_the_base_declaration() -> None:
    """One view: the fold and the witness both read the nearest declaration, so a subclass
    that has not declared folds every entry, as the base does."""

    class _Undeclared(ReconstructionTrainingStrategy):
        pass

    assert declared_inline_losses(_Undeclared) == frozenset({"pinn"})
    assert object.__new__(_Undeclared)._inline_skip_set() == frozenset({"pinn"})


def test_a_declared_subclass_replaces_the_skip_set_with_its_own_terms() -> None:
    """Bloch synthesis computes l1 and segmentation_dice inline and declares exactly those."""
    from spectramr.infrastructure.training.strategies.bloch_synth_strategy import (
        BlochSynthesisStrategy,
    )

    assert issubclass(BlochSynthesisStrategy, ReconstructionTrainingStrategy)
    declared = declared_inline_losses(BlochSynthesisStrategy)
    assert declared == frozenset({"l1", "segmentation_dice"})
    assert BlochSynthesisStrategy.folds_image_losses is True


def test_recoverability_vib_owns_its_l1_and_folds_nothing() -> None:
    """A subclass whose ``_compute_losses_impl`` neither calls the parent nor the fold."""
    from spectramr.infrastructure.training.strategies.recoverability_vib_strategy import (
        RecoverabilityVIBStrategy,
    )

    assert RecoverabilityVIBStrategy.inline_losses == frozenset({"l1"})
    assert RecoverabilityVIBStrategy.folds_image_losses is False


def test_the_inline_l1_weight_comes_from_the_loss_weight_table() -> None:
    """One owner (mrixfields review 2026-09-03): ``losses.image_losses[l1].weight`` through
    the table; an arm without an l1 entry cannot weight a term it never declared."""
    from types import SimpleNamespace

    import pytest

    s = ReconstructionTrainingStrategy.__new__(ReconstructionTrainingStrategy)
    s.loop_state = LoopState()
    s.config = SimpleNamespace(
        losses=SimpleNamespace(
            image_losses=[{"name": "l1", "weight": 0.25}], kspace_losses=[], complex_losses=[]
        )
    )
    assert s._declared_inline_l1_weight() == 0.25
    s.config = SimpleNamespace(
        losses=SimpleNamespace(
            image_losses=[{"name": "hfen", "weight": 1.0}], kspace_losses=[], complex_losses=[]
        )
    )
    with pytest.raises(ValueError, match="losses.image_losses"):
        s._declared_inline_l1_weight()


class _UnitResidual(torch.nn.Module):
    """A PDE whose residual is 1 everywhere, so the module returns exactly its weight."""

    def compute_residual(self, u: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(u)


def _pinn_settings(image_losses: list[dict], **pinn: object):
    from spectramr.config.settings import TrainingSettings

    return TrainingSettings.settings_from_dict(
        {
            "model": {"model_type": "unet"},
            "data": {"dataset_type": "synthetic"},
            "optimization": {},
            "logging": {},
            "physics": {"pinn": {"enabled": True, **pinn}},
            "losses": {"policy": {"output_domain": "image"}, "image_losses": image_losses},
        }
    )


def _pinn_host(settings) -> ReconstructionTrainingStrategy:
    s = ReconstructionTrainingStrategy.__new__(ReconstructionTrainingStrategy)
    s.loop_state = LoopState()
    s.config, s.device = settings, torch.device("cpu")
    return s


def test_the_pinn_term_is_weighted_once_by_its_declared_entry() -> None:
    """Built at lambda_pde and weighted again at the stack, the term was counted twice."""
    from spectramr.models.losses.computers import UnifiedReconstructionLossComputer

    settings = _pinn_settings([{"name": "l2", "weight": 1.0}, {"name": "pinn", "weight": 0.1}])
    module = _pinn_host(settings)._build_pinn_module()
    assert module is not None and module.weight == 1.0
    module.pde = _UnitResidual()
    target = torch.rand(2, 1, 8, 8)
    pred = target.clone().requires_grad_(True)

    out = UnifiedReconstructionLossComputer(settings, torch.device("cpu")).compute(
        pred=pred, target=target, iteration=0, pinn_loss=module(pred)
    )

    assert float(out.total.detach()) == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("image_losses", "pinn", "match"),
    [
        ([{"name": "pinn", "weight": 0.1}], {"lambda_pde": 0.1}, "lambda_pde is no longer read"),
        ([{"name": "pinn", "weight": 0.1}], {"boundary_condition": "dirichlet"}, "read by no PDE"),
        ([{"name": "l2", "weight": 1.0}], {}, "no loss list declares"),
        ([{"name": "pinn", "weight": 0.1}], {"enabled": False}, "enabled is not true"),
    ],
)
def test_the_pinn_weight_has_one_declaration(image_losses, pinn, match) -> None:
    from spectramr.domain.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match=match):
        _pinn_host(_pinn_settings(image_losses, **pinn))._build_pinn_module()


def test_multislice_flag_is_read_without_a_hasattr_fallback() -> None:
    """`multislice_enabled` was undeclared, so the `hasattr` guard was always
    False and `is_multislice` could never be True — the flag both docstrings
    advertise as replacing shape heuristics never fired (pitfall #16)."""
    import inspect

    from spectramr.config.schemas.data import DataConfigSchema
    from spectramr.infrastructure.training.strategies import reconstruction

    assert DataConfigSchema().multislice_enabled is False
    assert DataConfigSchema(multislice_enabled=True).multislice_enabled is True
    src = inspect.getsource(reconstruction)
    assert 'hasattr(config.data, "multislice_enabled")' not in src
    assert "multislice_enabled = config.data.multislice_enabled" in src


class TestCoilMapsReachTheLosses:
    """The maps reached the MODEL's forward and stopped there.

    ``_prepare_generator_inputs`` passes ``batch_context['coil_sensitivities']``
    to the model as ``sensitivity_maps``, but the declarative loss terms are
    invoked through ``UnifiedReconstructionLossComputer.compute``, whose
    ``_call_safe_loss`` filters kwargs by signature -- so a term needing the
    coil geometry was called as ``(pred, target)`` and raised. The maps are a
    loss kwarg too now.
    """

    def test_the_strategy_threads_the_maps_into_the_loss_computer(self) -> None:
        """Source-level, because constructing the strategy needs a built model."""
        import inspect

        from spectramr.infrastructure.training.strategies.engine.reconstruction_parts import (
            ReconstructionLossInputs,
        )
        from spectramr.infrastructure.training.strategies.reconstruction import (
            ReconstructionTrainingStrategy,
        )

        source = inspect.getsource(ReconstructionTrainingStrategy._loss_inputs)
        assert 'batch_context["coil_sensitivities"]' in source, (
            "the strategy no longer threads the coil maps into the loss computer, so "
            "a term like coil_subspace_residual is invoked as (pred, target) and raises"
        )
        engine = inspect.getsource(ReconstructionTrainingStrategy._step_engine)
        adapter = inspect.getsource(ReconstructionLossInputs.adapt)
        assert "split=self._loss_inputs" in engine and "**loss_context" in adapter, (
            "the threaded kwargs no longer reach compute()"
        )

    def test_it_is_conditional_so_armless_runs_are_untouched(self) -> None:
        """An arm with no maps must not gain a `coil_sensitivities=None` kwarg."""
        import inspect

        from spectramr.infrastructure.training.strategies.reconstruction import (
            ReconstructionTrainingStrategy,
        )

        source = inspect.getsource(ReconstructionTrainingStrategy._loss_inputs)
        assert 'if batch_context.get("coil_sensitivities") is not None:' in source


class TestTheCoNEXLossMaskReachesTheLoss:
    """``loss_mask`` travels subject -> collate -> TrainingBatch -> loss context.

    Driven through the real transform, collation, ``BatchAdapter`` and
    ``_compute_losses_impl`` on the committed CoNEX arm's config, with a spy
    model and a spy loss, because the defect this guards is a key that every
    stage accepts and none forwards: the loss would then raise at the first step
    (``masked_kspace_l2`` refuses to score without the mask).
    """

    _ARM = "experiments/inprogress/self_supervised/conex_r2_independent_m4raw.yaml"

    @staticmethod
    def _batch(with_mask: bool = True):
        import torch

        import spectramr.data.plane as tio
        from spectramr.data.batch_types import BatchAdapter
        from spectramr.data.collation.strategies import ImageCollateStrategy
        from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking
        from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform

        subjects = []
        for i in range(2):
            data = torch.randn(8, 16, 32, 1, generator=torch.Generator().manual_seed(i))
            data[:, :, :4] = 0.0
            subject = tio.Subject(
                input=tio.ScalarImage(tensor=data.clone()),
                target=tio.ScalarImage(tensor=data + 0.1),
            )
            subject["file_id"] = f"scan{i}"
            # The arm scores sense_magnitude (coil_maps_missing: raise), so its batches carry maps.
            subject = ESPIRiTSensitivityTransform(acs_size=8, kernel_size=3, keys=["input"])(subject)
            subjects.append(ComplementaryRepMasking(2.0, 0.125)(subject))
        collated = ImageCollateStrategy(squeeze_depth_dim=True).collate(subjects)
        if not with_mask:
            collated.pop("loss_mask")
        return collated, BatchAdapter.from_dict(collated)

    def _strategy(self, loss):
        from unittest.mock import MagicMock

        import torch

        from spectramr.config.settings import TrainingSettings
        from tests.utils.mock_environment import create_mock_training_env

        class _Spy(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gain = torch.nn.Parameter(torch.ones(()))

            def forward(self, x, **_):
                return x * self.gain

        cfg = TrainingSettings.from_yaml(self._ARM)
        env = create_mock_training_env(config=cfg, device="cpu", generator=_Spy())
        env.losses = {"masked_kspace_l2": loss}
        return ReconstructionTrainingStrategy(
            env=env,
            logging_service=MagicMock(),
            metrics_service=MagicMock(),
            checkpoint_service=MagicMock(),
        )

    @staticmethod
    def _spy_loss():
        from spectramr.models.losses.masked_kspace_l2_loss import MaskedKSpaceL2Loss

        class _SpyLoss(MaskedKSpaceL2Loss):
            def __init__(self) -> None:
                super().__init__()
                self.seen: list = []

            def forward(self, pred, target, loss_mask=None):
                self.seen.append(loss_mask)
                return super().forward(pred, target, loss_mask=loss_mask)

        return _SpyLoss()

    def test_the_mask_the_transform_drew_is_the_one_the_loss_receives(self) -> None:
        import torch

        collated, batch = self._batch()
        loss = self._spy_loss()
        out = self._strategy(loss)._compute_losses_impl(
            batch.input, batch.target, 0, batch=batch, iteration=1
        )
        assert len(loss.seen) == 1
        assert torch.equal(loss.seen[0], collated["loss_mask"])
        assert loss.seen[0].shape == (2, 1, 16, 32)
        # The CoNEX objective is the masked term and nothing else: an undeclared
        # l1 resolves to its schema default 10.0 over the WHOLE residual unless the
        # arm pins it off, which would make every mask the full-target bound.
        assert set(out) & {"l1", "l2"} == set()
        assert torch.allclose(out["g_total_loss"], out["masked_kspace_l2"])

    def test_a_batch_without_the_mask_fails_loudly(self) -> None:
        """Planted violation: drop the key and the step must raise, not score all lines."""
        import pytest

        _, batch = self._batch(with_mask=False)
        strategy = self._strategy(self._spy_loss())
        with pytest.raises(ValueError, match="loss_mask"):
            strategy._compute_losses_impl(batch.input, batch.target, 0, batch=batch, iteration=1)

    def test_val_loss_is_the_masked_objective_not_a_whole_kspace_l1(self) -> None:
        """val_loss was an L1 over every line, flat at ~10x the masked training loss."""
        collated, batch = self._batch()
        loss = self._spy_loss()
        strategy = self._strategy(loss)
        strategy.loop_state = types.SimpleNamespace(iteration=1, epoch=0)
        pred = batch.input * 0.5
        val_loss = strategy._validation_loss(batch.input, batch.target, pred, {}, batch)
        assert torch.equal(loss.seen[-1], collated["loss_mask"])
        expected = loss(pred, batch.target, loss_mask=collated["loss_mask"])
        assert torch.allclose(val_loss, expected)

    def test_val_loss_without_a_loss_mask_fails_as_training_does(self) -> None:
        import pytest

        _, batch = self._batch(with_mask=False)
        strategy = self._strategy(self._spy_loss())
        strategy.loop_state = types.SimpleNamespace(iteration=1, epoch=0)
        with pytest.raises(ValueError, match="loss_mask"):
            strategy._validation_loss(batch.input, batch.target, batch.input, {}, batch)


def test_val_loss_hands_a_coil_term_the_complex_maps_training_reads() -> None:
    """The n2n_d barrier arms raised at every validation batch: val_loss dropped the maps."""
    from spectramr.data.batch_types import BatchAdapter

    s = ReconstructionTrainingStrategy.__new__(ReconstructionTrainingStrategy)
    s.config = SimpleNamespace(model=SimpleNamespace(model_type="unet"))
    s.env = SimpleNamespace(generator=torch.nn.Identity(), losses={})
    s.pinn_module = None
    s.loop_state = SimpleNamespace(iteration=1, epoch=0)
    seen: dict = {}
    s.loss_computer = SimpleNamespace(
        compute=lambda **kw: seen.update(kw) or SimpleNamespace(total=torch.zeros(()))
    )
    x = torch.randn(2, 8, 8, 8)
    maps = torch.randn(2, 4, 8, 8, dtype=torch.complex64)
    # The loader serves both; the magnitude is what the alias table binds as `coil_maps`.
    batch = BatchAdapter.from_dict(
        {"input": x, "target": x, "sensitivity": maps.abs(), "sensitivity_complex": maps}
    )
    s._validation_loss(x, x, x, {}, batch)
    assert torch.equal(seen["coil_sensitivities"], maps)


class TestArmFValidationReadsTheCoilManifold:
    """Arm F's validation, end to end: ESPIRiT on the input, collate, adapter, strategy.

    An identity spy model on a synthetic 4-coil scene. Arm F scores the output
    projected onto the coil manifold, so the estimator graded is the projected
    identity, whose NEX-equivalence is about ``C`` (one coil's noise survives
    the projection), not the identity's 1 (#2616). Its true value is computed
    here from the noise-free scene. Every stage is the production one except
    the model.
    """

    _ARM = "experiments/inprogress/n2n/n2n_f_projection_m4raw.yaml"
    _C, _S = 4, 64

    _NOISE = 0.05  # per real/imaginary part, per coil pixel

    def _scene(self, seed: int):
        """``(maps, anatomy, gen)``; ``gen`` continues into the noise draws."""
        import torch

        s = self._S
        gen = torch.Generator().manual_seed(seed)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, s), torch.linspace(-1, 1, s), indexing="ij")
        anatomy = ((xx**2 + yy**2) < 0.6) * (1 + 0.3 * torch.randn(s, s, generator=gen))
        centres = [(-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)]
        maps = torch.stack([torch.exp(-((xx - a) ** 2 + (yy - b) ** 2)) for a, b in centres])
        maps = (maps / maps.pow(2).sum(0, keepdim=True).sqrt()).to(torch.complex64)
        return maps, anatomy, gen

    def _subject(self, seed: int):
        import torch

        import spectramr.data.plane as tio
        from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform
        from spectramr.infrastructure.physics.fft_ops import fft2c

        c, s = self._C, self._S
        maps, anatomy, gen = self._scene(seed)

        def rep():
            noise = torch.complex(torch.randn(c, s, s, generator=gen), torch.randn(c, s, s, generator=gen))
            return fft2c(maps * anatomy + self._NOISE * noise)

        def image(k):
            out = torch.zeros(2 * c, s, s, 1)
            out[0::2, ..., 0], out[1::2, ..., 0] = k.real, k.imag
            return tio.ScalarImage(tensor=out)

        reps = [rep() for _ in range(4)]
        reference = (reps[2] + reps[3]) / 2
        subject = tio.Subject(input=image(reps[0]), target=image(reference),
                              kspace=image(reference), input_alt=image(reps[1]), heldout_a=image(reps[3]))
        return ESPIRiTSensitivityTransform(acs_size=24, keys=["input"])(subject)

    def test_every_declared_metric_fires_with_its_closed_form(self) -> None:
        from unittest.mock import MagicMock

        import torch

        from spectramr.config.settings import TrainingSettings
        from spectramr.data.batch_types import BatchAdapter
        from spectramr.data.collation.strategies import ImageCollateStrategy
        from tests.utils.mock_environment import create_mock_training_env

        class _Identity(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gain = torch.nn.Parameter(torch.ones(()))
                self.calls = 0

            def forward(self, x, **_):
                self.calls += 1
                return x * self.gain

        collated = ImageCollateStrategy(squeeze_depth_dim=True).collate(
            [self._subject(0), self._subject(1)]
        )
        batch = BatchAdapter.from_dict(collated)
        # The closed forms below are for the bare model; the arm's Monte-Carlo
        # estimator is driven separately in the next test.
        cfg = _without_recorrupted_inference(TrainingSettings.from_yaml(self._ARM))
        model = _Identity()
        env = create_mock_training_env(config=cfg, device="cpu", generator=model)
        strategy = ReconstructionTrainingStrategy(
            env=env, logging_service=MagicMock(), metrics_service=MagicMock(),
            checkpoint_service=MagicMock(),
        )
        with torch.no_grad():
            out = strategy.validation_step(batch.input, batch.target, batch_data=batch)

        for name in cfg.validation.scoring.compute:
            assert f"val_{name}" in out, f"val_{name} was declared and not reported"
        assert model.calls == 2  # the input, then input_alt for rep_variance / bias_squared
        # True N_eq of the projected identity: one excitation's noise energy over
        # its error to the noise-free scene, with the maps the batch carries.
        from spectramr.core.metrics.coil_manifold import coil_images
        from spectramr.infrastructure.physics.fft_ops import fft2c
        from spectramr.infrastructure.training.strategies.mixins.validation_measurement import (
            project_prediction,
        )

        projected, _ = project_prediction(batch.input, batch, "kspace")
        truth = torch.stack([fft2c(m * a) for m, a, _ in (self._scene(0), self._scene(1))])
        error = (coil_images(projected.squeeze(-1)) - coil_images(truth)).abs().square().sum()
        floor = 2 * self._C * self._S**2 * 2 * self._NOISE**2
        oracle = float(floor / error)
        assert oracle > 0.9 * self._C  # the projection, not the identity (which reads 1)
        # ESPIRiT maps estimated from one noisy repetition leak signal into the
        # null space (PAPER 3.4), which reads as reference noise and inflates
        # N_eq; 5.48 against 4.87 on this scene, and within 1 % with the true maps.
        assert abs(out["val_nex_equivalent"] / oracle - 1.0) < 0.2
        assert out["val_rep_variance"] > 0
        # sense_magnitude combines with S^H, and S^H P = S^H S S^H = S^H for normalised maps,
        # so the coil-manifold projection is invisible to PSNR under SENSE scoring.
        assert abs(out["val_psnr"] - out["val_zf_psnr"]) < 1e-3

    def test_the_arms_own_estimator_runs_j_forwards_per_input(self) -> None:
        """Arm F as declared: every metric fires on the mean over its J recorruptions."""
        from unittest.mock import MagicMock

        import torch

        from spectramr.config.settings import TrainingSettings
        from spectramr.data.batch_types import BatchAdapter
        from spectramr.data.collation.strategies import ImageCollateStrategy
        from tests.utils.mock_environment import create_mock_training_env

        class _Counting(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gain = torch.nn.Parameter(torch.ones(()))
                self.calls = 0

            def forward(self, x, **_):
                self.calls += 1
                return x * self.gain

        subjects = [self._subject(0), self._subject(1)]
        for subject in subjects:
            # What the normalization transform publishes on every m4raw subject.
            subject["kspace_scale"] = torch.tensor(80.0)
        collated = ImageCollateStrategy(squeeze_depth_dim=True).collate(subjects)
        collated.update(file_id=["a", "b"], slice_index=torch.tensor([0, 1]))
        batch = BatchAdapter.from_dict(collated)
        cfg = TrainingSettings.from_yaml(self._ARM)
        samples = cfg.validation.scoring.recorrupted_inference.samples
        model = _Counting()
        env = create_mock_training_env(config=cfg, device="cpu", generator=model)
        strategy = ReconstructionTrainingStrategy(
            env=env, logging_service=MagicMock(), metrics_service=MagicMock(),
            checkpoint_service=MagicMock(),
        )
        with torch.no_grad():
            out = strategy.validation_step(batch.input, batch.target, batch_data=batch)

        for name in cfg.validation.scoring.compute:
            assert f"val_{name}" in out, f"val_{name} was declared and not reported"
        assert model.calls == 2 * samples  # J on the input, J on input_alt


def _without_recorrupted_inference(cfg):
    """``cfg`` with ``validation.scoring.recorrupted_inference`` switched off."""
    scoring = cfg.validation.scoring.model_copy(update={"recorrupted_inference": None})
    validation = cfg.validation.model_copy(update={"scoring": scoring})
    return cfg.model_copy(update={"validation": validation})


class TestValidationBatchContext:
    """``validation_batch_context``: the one builder the metric pass and the image
    capture share (#2431)."""

    @staticmethod
    def _stub(enabled: bool, owns_dc: bool = False) -> tuple[SimpleNamespace, list]:
        calls: list = []

        def prepare(input_batch, target_batch, **kwargs):
            calls.append(kwargs.get("batch"))
            return {"mask": torch.ones(2, 1, 4, 4), "use_dc": False}

        stub = SimpleNamespace(
            validates_on_batch_context=enabled,
            _prepare_batch_context=prepare,
            _forward_reads_batch_context=lambda: owns_dc,
        )
        return stub, calls

    def test_the_base_strategy_keeps_the_bare_context(self) -> None:
        assert ReconstructionTrainingStrategy.validates_on_batch_context is False

    def test_off_returns_none_without_preparing_anything(self) -> None:
        stub, calls = self._stub(enabled=False)
        x = torch.zeros(2, 2, 4, 4)
        assert ReconstructionTrainingStrategy.validation_batch_context(stub, x, x, {"k": 1}) is None
        assert calls == []

    def test_on_without_a_batch_returns_none(self) -> None:
        stub, calls = self._stub(enabled=True)
        x = torch.zeros(2, 2, 4, 4)
        assert ReconstructionTrainingStrategy.validation_batch_context(stub, x, x, None) is None
        assert calls == []

    def test_on_prepares_from_the_batch_and_aligns_to_the_input(self) -> None:
        stub, calls = self._stub(enabled=True)
        x = torch.zeros(2, 2, 4, 4)
        batch = {"input": x}
        context = ReconstructionTrainingStrategy.validation_batch_context(stub, x, x, batch)
        assert calls == [batch]
        assert context["mask"].shape == (2, 1, 4, 4) and context["use_dc"] is False

    def test_a_misaligned_batch_field_raises(self) -> None:
        stub, _ = self._stub(enabled=True)
        x = torch.zeros(3, 2, 4, 4)
        with pytest.raises(ValueError, match="mask"):
            ReconstructionTrainingStrategy.validation_batch_context(stub, x, x, {"input": x})

    def test_a_generator_that_owns_a_dc_layer_gets_the_batch_context(self) -> None:
        stub, calls = self._stub(enabled=False, owns_dc=True)
        x = torch.zeros(2, 2, 4, 4)
        batch = {"input": x}
        context = ReconstructionTrainingStrategy.validation_batch_context(stub, x, x, batch)
        assert calls == [batch] and context["mask"].shape == (2, 1, 4, 4)

    def test_validation_step_hands_a_dc_generator_the_measurement_context(self, monkeypatch) -> None:
        """Training passes the measurement and mask to a DC layer; validation must too."""
        from spectramr.infrastructure.training.strategies.mixins.model_validation import (
            ModelValidationMixin,
        )

        seen: list = []
        monkeypatch.setattr(
            ModelValidationMixin,
            "validation_step",
            lambda self, x, y, **kw: seen.append(kw.get("batch_context")) or {},
        )
        x = torch.zeros(2, 2, 4, 4)
        context = {"use_dc": True, "measured_kspace": x, "mask": torch.ones(2, 1, 4, 4)}
        for dc_layer, expected in ((object(), context), (None, None)):
            strategy = object.__new__(ReconstructionTrainingStrategy)
            strategy.env = None
            strategy.dc_layer = dc_layer
            strategy._prepare_batch_context = lambda *a, **k: dict(context)
            seen.clear()
            strategy.validation_step(x, x, batch_data={"input": x})
            if expected is None:
                assert seen[0] is None
            else:
                assert seen[0]["use_dc"] is True and seen[0]["measured_kspace"] is not None


# ---------------------------------------------------------------------------
# #2759: the generic forward is not a diffusion process. A backbone that names
# ``timesteps`` (complex_unet, nafnet, ...) used to receive torch.rand(B) in
# training and zeros at validation, and any ``**kwargs`` forward received the
# random draw too. Time-conditioned subclasses draw their own t.
# ---------------------------------------------------------------------------


class _TimeSpy(torch.nn.Module):
    """Records the ``timesteps`` each forward received."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[torch.Tensor | None] = []

    def forward(self, x, timesteps=None):
        self.seen.append(timesteps)
        return x


class _KwargsSpy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[dict] = []

    def forward(self, x, **kwargs):
        self.seen.append(dict(kwargs))
        return x


class _DDPLike(torch.nn.Module):
    """A training wrapper: ``**kwargs`` forward, the real model under ``.module``."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.module = inner

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class _AliasLike(torch.nn.Module):
    """A model-level pass-through (``_BackboneAlias``): not a training wrapper."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.backbone = inner

    def forward(self, x, *args, **kwargs):
        return self.backbone(x, *args, **kwargs)


def _time_host(generator: torch.nn.Module) -> ReconstructionTrainingStrategy:
    host = ReconstructionTrainingStrategy.__new__(ReconstructionTrainingStrategy)
    config = SimpleNamespace(
        model=SimpleNamespace(model_type="complex_unet", input_type="image"),
        data=SimpleNamespace(multislice_enabled=False, multi_contrast=SimpleNamespace(enabled=False)),
        training=SimpleNamespace(),
        validation=None,
    )
    host.env = SimpleNamespace(generator=generator, config=config)
    host.state = SimpleNamespace(config=config)
    host.config = config
    host.logging_service = None
    host.dc_layer = None
    return host


def _time_ctx() -> dict:
    return {"use_dc": False, "multimodal_inputs": None, "measured_kspace": None}


class TestNoDiffusionTimestepsOnTheGenericForward:
    def test_train_and_validation_condition_on_the_same_fixed_t(self) -> None:
        """Planted: the old code drew a fresh t per training call and 0 at validation."""
        spy = _TimeSpy()
        host = _time_host(spy)
        x = torch.randn(3, 2, 8, 8)
        for _ in range(2):  # the two forwards of one Rep-EI step
            _lr, kw = host._prepare_generator_inputs(_time_ctx(), x, validation=False)
            spy(x, **kw)
        host._validation_forward(x, _time_ctx())
        assert len(spy.seen) == 3
        for t in spy.seen:
            assert t is not None and torch.equal(t, torch.zeros(3))

    def test_a_kwargs_forward_sees_the_same_fixed_t_on_both_splits(self) -> None:
        """Planted: a ``**kwargs`` pass-through (``_BackboneAlias``) drew random t too."""
        spy = _KwargsSpy()
        host = _time_host(spy)
        x = torch.randn(2, 2, 8, 8)
        for _ in range(2):
            _lr, kw = host._prepare_generator_inputs(_time_ctx(), x, validation=False)
            spy(x, **kw)
        host._validation_forward(x, _time_ctx())
        for seen in spy.seen:
            assert torch.equal(seen["timesteps"], torch.zeros(2))

    @pytest.mark.parametrize("wrapper_cls", [_DDPLike, _AliasLike])
    def test_a_wrapped_backbone_keeps_its_validation_t(self, wrapper_cls: type) -> None:
        """Validation/predict must not change for a checkpoint behind a pass-through
        wrapper, whether or not ``unwrap_model`` peels it."""
        spy = _TimeSpy()
        host = _time_host(wrapper_cls(spy))
        x = torch.randn(2, 2, 8, 8)
        host._validation_forward(x, _time_ctx())
        assert torch.equal(spy.seen[-1], torch.zeros(2))

    def test_the_time_conditioned_subclasses_draw_their_own_t(self) -> None:
        """They own both forwards, so the generic seam never feeds their t."""
        from spectramr.infrastructure.training.strategies.doob_bridge_strategy import (
            DoobBridgeStrategy,
        )
        from spectramr.infrastructure.training.strategies.field_guided_diffusion_strategy import (
            FieldGuidedDiffusionStrategy,
        )
        from spectramr.infrastructure.training.strategies.generative_refiner_strategy import (
            GenerativeRefinerStrategy,
        )
        from spectramr.infrastructure.training.strategies.ulf_dps_strategy import (
            UlfDpsStrategy,
        )

        for cls in (
            DoobBridgeStrategy,
            FieldGuidedDiffusionStrategy,
            GenerativeRefinerStrategy,
            UlfDpsStrategy,
        ):
            owner = cls._validation_forward.__qualname__.split(".")[0]
            assert owner == cls.__name__, f"{cls.__name__}._validation_forward is inherited"
            self._check_own_draw(cls)

    @staticmethod
    def _check_own_draw(cls: type) -> None:
        """The net is told the ``t`` its input was noised at, and ``t`` is a fresh draw."""
        from spectramr.infrastructure.training.step_io import TrainingStepInput
        from spectramr.infrastructure.training.strategies.eps_matching import (
            make_alphas_cumprod,
            q_sample,
        )
        from tests.unit.infrastructure.training.strategies._inline_step import inline_strategy

        acp = make_alphas_cumprod(1000)
        host = inline_strategy(
            cls,
            None,
            _alphas_cumprod=lambda device, dtype: acp,
            _db_residual=False,
            _fgd_guidance_prob=0.0,
        )
        x0 = torch.rand(8, 1, 4, 4)
        batch = {"input": x0, "target": x0, "field_strength_target": torch.full((8,), 7.0)}
        step = TrainingStepInput(input_batch=batch, target_batch=x0, epoch=0, iteration=0)
        torch.manual_seed(0)
        first, second = host._step_inputs(step), host._step_inputs(step)
        t = first.forward_kwargs["timesteps"]
        assert t.shape == (8,) and t.unique().numel() > 1, cls.__name__
        assert not torch.equal(t, second.forward_kwargs["timesteps"]), cls.__name__
        noise = first.batch_context.get("noise", first.batch_context["target"])
        torch.testing.assert_close(first.model_input, q_sample(x0, t, noise, acp))


def test_the_step_lives_on_a_baseless_mixin_so_composition_adds_no_depth() -> None:
    """NoiseToNoiseStrategy reuses the step by composing the same bases, not by
    subclassing, so no strategy's inheritance depth rises (non-negotiable 20)."""
    from spectramr.infrastructure.training.strategies.n2n_strategy import NoiseToNoiseStrategy
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionStepMixin,
        ReconstructionTrainingStrategy,
    )

    assert ReconstructionStepMixin.__bases__ == (object,)
    assert "_compute_losses_impl" in ReconstructionStepMixin.__dict__
    assert ReconstructionTrainingStrategy not in NoiseToNoiseStrategy.__mro__
    assert NoiseToNoiseStrategy.__bases__[1:] == ReconstructionTrainingStrategy.__bases__[1:]



class TestTheNIGTensorReachesTheEvidentialLoss:
    """exp_09: the structural losses see gamma; the evidential loss sees all four channels."""

    _ARMS = "experiments/inprogress/10_paradigms/exp_09_{}.yaml"

    @staticmethod
    def _spy():
        import torch

        class _NIG(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(4))

            def forward(self, x, **_):
                f = torch.nn.functional.softplus
                s = self.scale
                return torch.cat(
                    [x * s[0], f(x * s[1]) + 1e-4, f(x * s[2]) + 1.0001, f(x * s[3]) + 1e-4], dim=1
                )

        return _NIG()

    def _build(self, arm, losses):
        from unittest.mock import MagicMock

        from spectramr.config.settings import TrainingSettings
        from tests.utils.mock_environment import create_mock_training_env

        cfg = TrainingSettings.from_yaml(self._ARMS.format(arm))
        env = create_mock_training_env(config=cfg, device="cpu", generator=self._spy())
        env.losses = losses
        return ReconstructionTrainingStrategy(
            env=env,
            logging_service=MagicMock(),
            metrics_service=MagicMock(),
            checkpoint_service=MagicMock(),
        )

    def _run(self, arm, losses):
        from unittest.mock import MagicMock

        import torch

        from spectramr.config.settings import TrainingSettings
        from spectramr.data.batch_types import BatchAdapter
        from tests.utils.mock_environment import create_mock_training_env

        model = self._spy()
        cfg = TrainingSettings.from_yaml(self._ARMS.format(arm))
        env = create_mock_training_env(config=cfg, device="cpu", generator=model)
        env.losses = losses
        strategy = ReconstructionTrainingStrategy(
            env=env,
            logging_service=MagicMock(),
            metrics_service=MagicMock(),
            checkpoint_service=MagicMock(),
        )
        g = torch.Generator().manual_seed(0)
        batch = BatchAdapter.from_dict(
            {"input": torch.rand(2, 1, 16, 16, generator=g), "target": torch.rand(2, 1, 16, 16, generator=g)}
        )
        out = strategy._compute_losses_impl(batch.input, batch.target, 0, batch=batch, iteration=1)
        out["g_total_loss"].backward()
        return out, model.scale.grad

    def test_the_evidential_loss_trains_all_four_channels(self) -> None:
        from spectramr.models.losses.evidential_loss import EvidentialLoss

        out, grad = self._run("evidential_learning", {"evidential": EvidentialLoss(coeff=0.01)})
        assert torch.all(grad.abs() > 0), grad
        assert torch.isfinite(out["nig_epistemic_var"]) and out["nig_epistemic_var"] > 0

    def test_the_epistemic_column_is_declared_for_the_csv(self) -> None:
        """The CSV header is built from declared keys; an undeclared stamp is dropped."""
        from spectramr.pipelines.training.loop.csv_columns import resolve_producer_declared_columns

        strategy = self._build("evidential_learning", {})
        assert "nig_epistemic_var" in resolve_producer_declared_columns(strategy)

    def test_mse_on_the_mean_leaves_the_evidence_untrained(self) -> None:
        """The control: only gamma's scale moves."""
        _, grad = self._run("control_mse", {"l2": torch.nn.MSELoss()})
        assert grad[0].abs() > 0
        assert torch.all(grad[1:] == 0), grad


class TestTheLossComputerComponentsReachTheCsv:
    """``loss_nonfinite_substitutions`` was discarded on every CoNEX step (header had no column)."""

    def test_the_base_step_forwards_its_computers_components(self) -> None:
        assert ReconstructionTrainingStrategy.forwards_loss_components is True

    def test_a_subclass_that_replaces_the_step_does_not_promise_them(self) -> None:
        from spectramr.infrastructure.training.strategies.equivariant_imaging_strategy import (
            EquivariantImagingStrategy,
        )
        from spectramr.infrastructure.training.strategies.ssdu_strategy import (
            SSDUReconstructionStrategy,
        )

        class _KeepsTheStep(ReconstructionTrainingStrategy):
            pass

        class _ReplacesTheStep(ReconstructionTrainingStrategy):
            def _compute_losses_impl(self, *a, **kw):
                return {}

        class _Declares(_ReplacesTheStep):
            forwards_loss_components = True

        class _AddsTerms(ReconstructionTrainingStrategy):
            def _plan_step(self, step):
                return step, ()

        class _InheritsTerms(_AddsTerms):
            pass

        for cls in (_AddsTerms, _InheritsTerms, _ReplacesTheStep):
            assert not cls.runs_plain_step()
            assert cls.forwards_loss_components is False
            assert object.__new__(cls)._validation_loss(None, None, None, {}, None) is NotImplemented
        assert _KeepsTheStep.runs_plain_step()
        assert object.__new__(_KeepsTheStep).applies_declared_post_model()
        assert not object.__new__(_AddsTerms).applies_declared_post_model()

        assert _KeepsTheStep.forwards_loss_components is True
        assert _ReplacesTheStep.forwards_loss_components is False
        assert _Declares.forwards_loss_components is True
        assert EquivariantImagingStrategy.forwards_loss_components is False
        assert SSDUReconstructionStrategy.forwards_loss_components is False


class TestTwoFieldForwardGetsEachField:
    """#197: a forward declaring ``field_strength`` AND ``field_strength_target`` gets each under
    its own name; the target-first rule for one-field forwards fed the renderer 7 T twice."""

    @staticmethod
    def _kwargs(generator) -> dict:
        from types import SimpleNamespace

        import torch

        from spectramr.infrastructure.training.strategies.reconstruction import (
            ReconstructionTrainingStrategy,
        )

        s = object.__new__(ReconstructionTrainingStrategy)
        s.env = SimpleNamespace(generator=generator)
        s.config = SimpleNamespace(
            training=SimpleNamespace(enforce_output_range=False),
            losses=SimpleNamespace(lambda_deep_supervision=0.0),
            model=SimpleNamespace(model_type="test", in_channels=1),
            data=SimpleNamespace(multislice_enabled=False, multi_contrast=SimpleNamespace(enabled=False)),
            validation=None,
        )
        s.logging_service = None
        s._needs_kspace_adjoint = lambda batch_context: False
        s._is_implicit_model = lambda: False
        ctx = {
            "use_dc": False,
            "field_strength": torch.tensor([0.1, 3.0]),
            "field_strength_target": torch.tensor([7.0, 7.0]),
        }
        _, kwargs = s._prepare_generator_inputs(ctx, torch.rand(2, 1, 4, 4), validation=True)
        return kwargs

    def test_two_field_forward(self) -> None:
        import torch

        class _TwoField(torch.nn.Module):
            def forward(self, x, *, field_strength, field_strength_target, **_):
                return x

        kwargs = self._kwargs(_TwoField())
        assert kwargs["field_strength"].tolist() == pytest.approx([0.1, 3.0])
        assert kwargs["field_strength_target"].tolist() == [7.0, 7.0]

    def test_one_field_forward_keeps_the_target_first_rule(self) -> None:
        import torch

        class _OneField(torch.nn.Module):
            def forward(self, x, *, field_strength, **_):
                return x

        kwargs = self._kwargs(_OneField())
        assert kwargs["field_strength"].tolist() == [7.0, 7.0]
        assert "field_strength_target" not in kwargs


def _post_model_train_step(adapters: dict, inp: torch.Tensor, tgt: torch.Tensor) -> dict:
    """Run the real train_step and reconstruction loss step with a stand-in generator."""
    import contextlib
    import types

    from torch import nn

    from spectramr.config.schemas.adapters import AdaptersConfigSchema
    from spectramr.infrastructure.builders.leaf.adapter_builders import AdapterChainBuilder

    seen: dict = {}

    class _Computer:
        def compute(self, *, pred, target, **_):
            seen["pred"], seen["target"] = pred, target
            return types.SimpleNamespace(total=(pred - target).abs().mean(), components={})

    st = object.__new__(ReconstructionTrainingStrategy)
    st.loop_state = LoopState()
    st.config = types.SimpleNamespace(
        model=types.SimpleNamespace(model_type="unet_recon", in_channels=1, out_channels=1),
        training=types.SimpleNamespace(
            strategy_class=None, tall_sr=None, enforce_output_range=False
        ),
    )
    st.adapter_chains = AdapterChainBuilder(AdaptersConfigSchema(**adapters)).build()
    st.env = types.SimpleNamespace(
        discriminator=None, generator=nn.Conv2d(1, 1, 1), opt_g=None, losses={}
    )
    st.device = torch.device("cpu")
    st.amp_helper = types.SimpleNamespace(get_autocast_context=contextlib.nullcontext)
    st.pinn_module = None
    st.loss_computer = _Computer()
    st._loss_dict_reuse = {}
    st._prepare_model_input = lambda x: x
    st._ensure_input_contract_guard = lambda: None
    st._prepare_batch_context = lambda i, t, **k: {"hr": t}
    st._prepare_generator_inputs = lambda bc, x: (x, {})
    st._apply_input_conditioning = lambda x, bc: x
    st._compute_training_metrics = lambda **k: {}
    st._handle_anomalies = lambda losses, metrics, epoch: losses
    (step,) = st.train_step({}, epoch=0, input_batch=inp, target_batch=tgt, iteration=1)
    step["closure"]()
    return seen


def test_post_model_gather_reaches_the_loss_with_the_volume_shape() -> None:
    """Slice on pre_model, gather on post_model, 3-D target."""
    inp, tgt = torch.rand(2, 1, 3, 4, 5), torch.rand(2, 1, 3, 4, 5)
    seen = _post_model_train_step(
        {"pre_model": [{"name": "slice_3d_to_2d"}], "post_model": [{"name": "gather_2d_to_3d"}]},
        inp,
        tgt,
    )
    assert seen["pred"].shape == tgt.shape == seen["target"].shape


def test_post_model_without_its_context_raises_instead_of_guessing() -> None:
    """A gather with no 5-D model input has no depth to read."""
    with pytest.raises(ValueError, match="pre-slice input shape"):
        _post_model_train_step(
            {"post_model": [{"name": "gather_2d_to_3d"}]},
            torch.rand(6, 1, 4, 5),
            torch.rand(6, 1, 4, 5),
        )


def test_reconstruction_applies_a_declared_post_model() -> None:
    assert object.__new__(ReconstructionTrainingStrategy).applies_declared_post_model()


def test_image_domain_input_is_never_taken_as_measured_kspace_for_the_adjoint() -> None:
    """A model-domain image must not reach the k-space adjoint as if it were k-space."""
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    cfg = SimpleNamespace(
        model=SimpleNamespace(
            model_type="pilot", input_type="kspace", in_channels=1, out_channels=1
        ),
        data=SimpleNamespace(
            dataset_type="kspace",
            coils=SimpleNamespace(processing_mode="none"),
            processing=SimpleNamespace(enable_kspace_normalization=False),
            acquisition=None,
            domain=None,
            multislice_enabled=False,
            multi_contrast=SimpleNamespace(enabled=False),
        ),
        training=SimpleNamespace(),
        physics=None,
    )
    s = object.__new__(ReconstructionTrainingStrategy)
    s.config = cfg
    s.env = SimpleNamespace(config=cfg, generator=torch.nn.Identity())
    s.state = SimpleNamespace(config=cfg)
    s.dc_layer = None
    s.device = torch.device("cpu")
    s.logging_service = None
    s._kspace_bridge = True
    s._kspace_bridge_checked = False
    s._input_converted_to_image = True
    image = torch.rand(1, 1, 16, 16)

    ctx = s._prepare_batch_context_reconstruction(image, image)
    assert ctx.get("measured_kspace") is None
    with pytest.raises(ValueError, match="already image-domain"):
        s._prepare_generator_inputs(ctx, image)

    # Real-stacked k-space the preparation did not recognise is still k-space: the
    # declared domain reads "image" but nothing was converted, so the bridge runs.
    s._input_converted_to_image = False
    from spectramr.infrastructure.physics.fft_ops import fft2c

    spectrum = fft2c(torch.rand(1, 1, 16, 16).to(torch.complex64))
    kspace = torch.cat([spectrum.real, spectrum.imag], dim=1)
    ctx = s._prepare_batch_context_reconstruction(kspace, kspace)
    assert ctx.get("measured_kspace") is kspace
    bridged, _ = s._prepare_generator_inputs(ctx, kspace)
    assert not torch.equal(bridged, kspace)


def test_multislice_aux_tensors_pair_sample_major_with_kspace() -> None:
    """B2-X1: mask and maps repeat per sample, like the (B, S, ...) k-space view."""
    import inspect

    from spectramr.infrastructure.training.strategies import reconstruction

    src = inspect.getsource(reconstruction)
    assert "repeat(num_slices" not in src
    assert src.count("repeat_interleave(num_slices, dim=0)") >= 4


def test_a_generator_that_reads_the_acquisition_gets_the_batch_context() -> None:
    """A solver declaring ``reads_acquisition`` is handed mask and maps; a network is not."""

    class _Solver(torch.nn.Module):
        reads_acquisition = True

    strategy = object.__new__(ReconstructionTrainingStrategy)
    strategy.dc_layer = None
    strategy.env = SimpleNamespace(generator=_Solver())
    assert strategy._forward_reads_batch_context() is True
    strategy.env = SimpleNamespace(generator=torch.nn.Linear(1, 1))
    assert strategy._forward_reads_batch_context() is False


def test_a_forward_that_names_the_measurement_gets_the_batch_context() -> None:
    """``varnet`` runs its DC inside the cascade, so it has no ``dc_layer``; its validation
    context held no k-space or mask and every DC step was skipped."""
    from spectramr.models.generators.unrolled_reconstruction_generator import (
        VariationalNetworkGenerator,
    )

    class _OpenForward(torch.nn.Module):
        def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            return x

    strategy = object.__new__(ReconstructionTrainingStrategy)
    strategy.dc_layer = None
    varnet = VariationalNetworkGenerator(in_channels=2, out_channels=2, num_stages=1)
    strategy.env = SimpleNamespace(generator=varnet)  # ty: ignore[invalid-assignment]
    assert strategy._forward_reads_batch_context() is True
    strategy.env = SimpleNamespace(generator=_OpenForward())  # ty: ignore[invalid-assignment]
    assert strategy._forward_reads_batch_context() is False


@pytest.mark.parametrize(("solver", "graded_on"), [(False, "raw"), (True, "transformed")])
def test_only_a_solver_changes_the_validation_objective(solver: bool, graded_on: str) -> None:
    """A generator without ``reads_acquisition`` scores the raw pair, as before."""

    class _StopError(Exception):
        pass

    def _loss_inputs(prediction, target, context):
        raise _StopError(prediction, target)

    network = torch.nn.Linear(1, 1)
    network.reads_acquisition = True  # an instance attribute is no declaration
    if solver:
        network = type("_Solver", (torch.nn.Module,), {"reads_acquisition": True})()
    strategy = object.__new__(ReconstructionTrainingStrategy)
    strategy.env = SimpleNamespace(generator=network)
    strategy.__dict__["config"] = SimpleNamespace(validation=None)
    strategy._loss_inputs = _loss_inputs
    pair = ("transformed", "transformed")
    strategy._apply_metric_transforms = lambda *args, **kwargs: pair
    raw = torch.zeros(1)
    with pytest.raises(_StopError) as stop:
        strategy._validation_loss(raw, raw, raw, {"coil_sensitivities": raw}, None)
    assert ("raw" if stop.value.args[0] is raw else "transformed") == graded_on


def test_a_solver_is_handed_its_arrays_and_density_weights() -> None:
    """The arrays come from their owners; the density weights ride the forward kwargs."""

    class _Solver(torch.nn.Module):
        reads_acquisition = True
        array_names = ("te",)

        def forward(self, x, dcf=None, solver_arrays=None):
            return x

    strategy = object.__new__(ReconstructionTrainingStrategy)
    strategy.dc_layer = None
    strategy.env = SimpleNamespace(generator=_Solver())
    block = SimpleNamespace(enabled=True, source="yaml_inline", defaults={"TE": [2.0, 4.0]})
    data = SimpleNamespace(
        acquisition_metadata=block,
        multislice_enabled=False,
        multi_contrast=SimpleNamespace(enabled=False),
        quantitative=SimpleNamespace(input_maps=["b1"]),
    )
    strategy.__dict__["config"] = SimpleNamespace(data=data, model=SimpleNamespace(in_channels=2))
    strategy._needs_kspace_adjoint = lambda context: False
    strategy._is_implicit_model = lambda: False
    x = torch.zeros(1, 2, 4, 4)
    context = {"use_dc": False, "dcf": x, "lr": x, "input_map_b1": x[:, :1] + 0.9}
    _, kwargs = strategy._prepare_generator_inputs(context, x, validation=True)
    assert kwargs["solver_arrays"]["te"].tolist() == [2.0, 4.0]
    assert torch.equal(kwargs["solver_arrays"]["b1"], torch.full((1, 4, 4), 0.9))
    assert kwargs["dcf"] is x


def test_a_solver_never_takes_the_kspace_bridge() -> None:
    """An image-or-k-space solver declares both domains; the strategy must not ``ifft2c``."""

    class _Solver(torch.nn.Module):
        reads_acquisition = True

    strategy = object.__new__(ReconstructionTrainingStrategy)
    strategy.env = SimpleNamespace(generator=_Solver())
    strategy._kspace_bridge = True
    assert strategy._needs_kspace_adjoint({}) is False


class TestTheLesionMaskReachesTheLoss:
    """``lesion_mask`` travels batch -> TrainingBatch -> loss inputs, in training and validation."""

    def test_training_and_validation_hand_the_batch_mask_to_the_losses(self) -> None:
        import torch

        from spectramr.data.batch_types import BatchAdapter

        helper = TestTheCoNEXLossMaskReachesTheLoss
        collated, _ = helper._batch()
        mask = torch.zeros(2, 1, 16, 32)
        mask[0, :, 4:8, 4:8] = 1.0
        batch = BatchAdapter.from_dict({**collated, "lesion_mask": mask})
        strategy = helper()._strategy(helper._spy_loss())

        context = strategy._prepare_batch_context(batch.input, batch.target, batch=batch)
        _, loss_context = strategy._loss_inputs(batch.input, batch.target, context)
        assert torch.equal(loss_context["lesion_mask"], mask)
        assert "available" not in loss_context

        marker = {"lesion_mask": False}
        real = BatchAdapter.from_dict({**collated, "available": marker})
        context = strategy._prepare_batch_context(real.input, real.target, batch=real)
        assert strategy._loss_inputs(real.input, real.target, context)[1]["available"] == marker

        seen: list = []

        def compute(**kwargs):
            seen.append(kwargs.get("lesion_mask"))
            return SimpleNamespace(total=torch.zeros(()))

        strategy.loss_computer = SimpleNamespace(compute=compute)
        strategy.loop_state = types.SimpleNamespace(iteration=1, epoch=0)
        strategy._validation_loss(batch.input, batch.target, batch.input * 0.5, {}, batch)
        assert len(seen) == 1 and torch.equal(seen[0], mask)
